"""LATO flow inference: sample a topology latent on a sparse structure and decode it to a mesh.

Pipeline
    1. The input mesh is normalized and voxelized into 128^3 active voxels (the sparse structure).
    2. The structured-latent flow model denoises Gaussian noise on those voxels into a LATO latent.
    3. The LATO VAE decoder upsamples the latent (128^3 -> 512^3), predicts vertices,
       and the connection head predicts edges, from which triangles are assembled.

Only the active-voxel structure of the input mesh is used; its vertices and faces are not.
"""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import trimesh
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from infer_vae_512 import build_single_mesh_batch, make_model, set_seed  # noqa: E402
from lato.flow import FlowEulerSampler, SLatFlowModel  # noqa: E402
from lato.flow.modules.sparse import SparseTensor as FlowSparseTensor  # noqa: E402
from lato.modules.sparse.basic import SparseTensor  # noqa: E402


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def load_flow_model(config: dict, checkpoint_path: str, device: torch.device) -> SLatFlowModel:
    model = SLatFlowModel(**config["flow"]).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Released checkpoints store the (EMA) weights under "flow"; raw training checkpoints use "denoiser".
    state_dict = checkpoint.get("flow", checkpoint.get("denoiser", checkpoint))
    if next(iter(state_dict)).startswith("module."):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"Loaded flow model from: {checkpoint_path}")
    return model


# ---------------------------------------------------------------------------
# Connectivity
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_edges(
    connection_head: torch.nn.Module,
    vertex_feats: torch.Tensor,
    threshold: float,
    batch_size: int = 4096,
    rescue_isolated: bool = True,
) -> np.ndarray:
    """Score all vertex pairs with the symmetric connection head and keep pairs above `threshold`.

    If `rescue_isolated` is set, every vertex left without an edge is connected to its
    highest-scoring partner, so the decoded mesh has no isolated vertices.
    """
    num_vertices = vertex_feats.shape[0]
    if num_vertices < 3:
        return np.empty((0, 2), dtype=np.int64)

    device = vertex_feats.device
    u_idx, v_idx = torch.triu_indices(num_vertices, num_vertices, offset=1, device=device)

    probs = []
    for start in range(0, u_idx.shape[0], batch_size):
        bu, bv = u_idx[start:start + batch_size], v_idx[start:start + batch_size]
        fu, fv = vertex_feats[bu], vertex_feats[bv]
        logits = connection_head(torch.cat([fu, fv], dim=-1)) + connection_head(torch.cat([fv, fu], dim=-1))
        probs.append(torch.sigmoid(logits).squeeze(-1).float())
    probs = torch.cat(probs)
    keep = probs > threshold

    if rescue_isolated:
        degree = torch.zeros(num_vertices, dtype=torch.long, device=device)
        degree.scatter_add_(0, u_idx[keep], torch.ones_like(u_idx[keep]))
        degree.scatter_add_(0, v_idx[keep], torch.ones_like(v_idx[keep]))
        isolated = degree == 0
        if isolated.any():
            # Best partner per vertex over both edge directions.
            src = torch.cat([u_idx, v_idx])
            pair = torch.arange(u_idx.shape[0], device=device).repeat(2)
            p = probs.repeat(2)
            best = torch.full((num_vertices,), -1.0, device=device)
            best.scatter_reduce_(0, src, p, reduce="amax")
            is_best = isolated[src] & (p == best[src])
            # One edge per isolated vertex (first maximum).
            first = torch.full((num_vertices,), pair.shape[0], dtype=torch.long, device=device)
            first.scatter_reduce_(0, src[is_best], torch.nonzero(is_best).squeeze(1), reduce="amin")
            chosen = first[isolated & (first < pair.shape[0])]
            keep[pair[chosen]] = True

    edges = torch.stack([u_idx[keep], v_idx[keep]], dim=1)
    return edges.cpu().numpy()


def build_triangles(edges: np.ndarray, num_vertices: int, fill_holes_max: int = 0) -> np.ndarray:
    """Return all 3-cliques of the edge graph; optionally close boundary loops of length <= fill_holes_max."""
    edge_set = {tuple(sorted((int(u), int(v)))) for u, v in edges if u != v}
    if not edge_set:
        return np.empty((0, 3), dtype=np.int64)

    adjacency = [set() for _ in range(num_vertices)]
    for u, v in edge_set:
        adjacency[u].add(v)
        adjacency[v].add(u)

    triangles = []
    edge_face_count = defaultdict(int)
    for u, v in edge_set:
        for w in adjacency[u] & adjacency[v]:
            if w > v:
                triangles.append((u, v, w))
                edge_face_count[(u, v)] += 1
                edge_face_count[(v, w)] += 1
                edge_face_count[(u, w)] += 1

    if fill_holes_max >= 3:
        boundary = defaultdict(list)
        for e in edge_set:
            if edge_face_count[e] <= 1:
                boundary[e[0]].append(e[1])
                boundary[e[1]].append(e[0])

        seen_loops = set()
        loops = []
        for start in boundary:
            stack = [(start, [start])]
            while stack:
                cur, path = stack.pop()
                for nxt in boundary[cur]:
                    if nxt == start and len(path) >= 3:
                        i = path.index(min(path))
                        fwd = path[i:] + path[:i]
                        rev = path[::-1]
                        j = rev.index(min(rev))
                        rev = rev[j:] + rev[:j]
                        key = tuple(min(fwd, rev))
                        if key not in seen_loops:
                            seen_loops.add(key)
                            loops.append(list(key))
                    elif nxt not in path and len(path) < fill_holes_max:
                        stack.append((nxt, path + [nxt]))

        existing = {tuple(sorted(t)) for t in triangles}
        for loop in loops:
            fan = [(loop[0], loop[k], loop[k + 1]) for k in range(1, len(loop) - 1)]
            for tri in fan:
                key = tuple(sorted(tri))
                if key not in existing:
                    existing.add(key)
                    triangles.append(tri)

    return np.asarray(triangles, dtype=np.int64)


def remove_elongated_faces(mesh: trimesh.Trimesh, max_edge_ratio: float) -> trimesh.Trimesh:
    """Drop faces whose longest/shortest edge ratio exceeds `max_edge_ratio`."""
    if len(mesh.faces) == 0:
        return mesh
    tri = mesh.vertices[mesh.faces]
    lengths = np.stack([
        np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1),
        np.linalg.norm(tri[:, 1] - tri[:, 2], axis=1),
        np.linalg.norm(tri[:, 2] - tri[:, 0], axis=1),
    ], axis=1)
    min_len, max_len = lengths.min(axis=1), lengths.max(axis=1)
    ratio = np.where(min_len > 1e-12, max_len / np.maximum(min_len, 1e-12), 0.0)
    mesh.update_faces(ratio <= max_edge_ratio)
    mesh.remove_unreferenced_vertices()
    return mesh


@torch.no_grad()
def decode_latent(vae, connection_head, latent: SparseTensor, mesh_cfg: dict, use_amp: bool) -> trimesh.Trimesh:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        decoded = vae.decode(
            latent,
            gt_vertex_voxels_list=[],
            training=False,
            inference_threshold=mesh_cfg["vertex_threshold"],
            vis_last_layer=False,
        )
        vertex = decoded[-1]["vertex"]
        coords = vertex["coords"]
        coords = (coords[:, 1:] if coords.shape[-1] == 4 else coords).float()
        edges = predict_edges(
            connection_head,
            vertex["feats"],
            threshold=mesh_cfg["edge_threshold"],
            batch_size=mesh_cfg.get("edge_batch_size", 4096),
            rescue_isolated=mesh_cfg.get("rescue_isolated", True),
        )

    faces = build_triangles(edges, coords.shape[0], mesh_cfg.get("fill_holes_max", 0) or 0)
    vertices = coords.cpu().numpy() / float(mesh_cfg["output_resolution"]) - 0.5
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh_cfg.get("max_edge_ratio"):
        mesh = remove_elongated_faces(mesh, mesh_cfg["max_edge_ratio"])
    if len(mesh.faces) > 0:
        trimesh.repair.fix_normals(mesh)
    print(f"  vertices: {len(mesh.vertices)}, edges: {len(edges)}, faces: {len(mesh.faces)}")
    return mesh


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(args) -> None:
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    mesh_cfg = dict(config["mesh"])
    for key in ("vertex_threshold", "edge_threshold"):
        if getattr(args, key) is not None:
            mesh_cfg[key] = getattr(args, key)
    sampling_cfg = config["sampling"]
    steps = args.steps or sampling_cfg["steps"]

    set_seed(args.seed)
    device = torch.device("cuda")
    use_amp = True

    vae, voxel_encoder, connection_head = make_model(config, args.vae_checkpoint, device)
    flow = load_flow_model(config, args.flow_checkpoint, device)
    sampler = FlowEulerSampler(sigma_min=sampling_cfg["sigma_min"])

    batch = build_single_mesh_batch(args.mesh, config, args.pc_sample_number)
    active_coords = batch["active_voxels_128"].to(device).int()
    print(f"Active voxels (128^3): {active_coords.shape[0]}")

    os.makedirs(args.output, exist_ok=True)
    mesh_name = os.path.splitext(os.path.basename(args.mesh))[0]

    if args.save_vae_recon:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            feats = voxel_encoder(
                p=batch["point_cloud_128"].to(device),
                sparse_coords=active_coords,
                res=128,
                bbox_size=(-0.5, 0.5),
            )
            latent, _ = vae.encode(SparseTensor(feats=feats, coords=active_coords))
        print("VAE reconstruction:")
        path = os.path.join(args.output, f"{mesh_name}_vae_recon.obj")
        decode_latent(vae, connection_head, latent, mesh_cfg, use_amp).export(path)
        print(f"  saved: {path}")

    # The released flow models are unconditional: the condition is an all-zero token sequence
    # with the shape of DINOv2 ViT-L/14-reg features at 518px (1374 x 1024).
    cond = torch.zeros(1, sampling_cfg["cond_tokens"], config["flow"]["cond_channels"], device=device)
    latent_dim = config["flow"]["in_channels"]

    for k in range(args.num_samples):
        set_seed(args.seed + k)
        noise = FlowSparseTensor(
            coords=active_coords,
            feats=torch.randn(active_coords.shape[0], latent_dim, device=device),
        )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            sample = sampler.sample(
                flow, noise, cond=cond, steps=steps, rescale_t=sampling_cfg.get("rescale_t", 1.0), verbose=True,
            )
        # The flow model and the VAE use different SparseTensor classes; convert explicitly.
        latent = SparseTensor(coords=sample.coords, feats=sample.feats.float())

        print(f"Sample {k} (seed {args.seed + k}):")
        path = os.path.join(args.output, f"{mesh_name}_flow_seed{args.seed + k}.obj")
        decode_latent(vae, connection_head, latent, mesh_cfg, use_amp).export(path)
        print(f"  saved: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate meshes with the LATO flow model.")
    parser.add_argument("--mesh", required=True, help="Input mesh (.obj/.ply/.glb) providing the sparse voxel structure.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "infer_flow_512.yaml"), help="Inference config.")
    parser.add_argument("--vae-checkpoint", default="checkpoints/128to512/vae/vae_128to512.pt", help="LATO VAE checkpoint.")
    parser.add_argument("--flow-checkpoint", default="checkpoints/128to512/flow/flow_128to512.pt", help="LATO flow checkpoint.")
    parser.add_argument("--output", default="outputs/flow", help="Output directory.")
    parser.add_argument("--num-samples", type=int, default=1, help="Number of samples (seeds seed, seed+1, ...).")
    parser.add_argument("--steps", type=int, default=None, help="Euler steps (default: config sampling.steps).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vertex-threshold", dest="vertex_threshold", type=float, default=None)
    parser.add_argument("--edge-threshold", dest="edge_threshold", type=float, default=None)
    parser.add_argument("--pc-sample-number", type=int, default=819200, help="Surface samples used for voxelization.")
    parser.add_argument("--save-vae-recon", action="store_true", help="Also save the VAE reconstruction of the input.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
