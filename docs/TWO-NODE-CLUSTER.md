# Two-node k3s cluster — real machines, real GPU scheduling

Upgrades this repo from "multi-node simulated in Docker on one laptop" to an actual cluster
spanning two physical machines with one real NVIDIA GPU.

```
┌──────────────────────────────────┐        ┌──────────────────────────────────┐
│ PC — Linux, x86_64, RTX 2070 S   │        │ Mac — arm64, Colima Linux VM     │
│ k3s SERVER (control plane)       │◄───────┤ k3s AGENT                        │
│ nvidia-device-plugin             │  LAN   │ CPU-only workloads               │
│   advertises nvidia.com/gpu: 1   │        │ RAG API · vector store           │
│ GPU: training, NuExtract3        │        │ Prometheus · Grafana             │
└──────────────────────────────────┘        └──────────────────────────────────┘
```

The GPU box is the **server**: it stays powered on, and the device plugin has to run where
the GPU is. The Mac joins as an agent.

## What this earns, honestly

**Claimable:**
- Real multi-node Kubernetes across two machines — not Docker-in-Docker.
- Real GPU scheduling: the device plugin advertises `nvidia.com/gpu: 1`, pods request it,
  the scheduler places them, and a pod without a request cannot touch the GPU.
- A **heterogeneous** cluster (arm64 + x86_64) — which forces multi-arch images and
  architecture-aware scheduling, a genuine production concern most home labs never hit.
- Slurm-on-Kubernetes becomes demonstrable for real, which is the Soperator story.

**Not claimable, and the README must say so:**
- **No multi-GPU NCCL all-reduce.** One GPU. Distributed training across these two nodes
  would pair a CUDA GPU with a CPU node, and the CPU would bottleneck every single step —
  that is pathological, not a demo. PyTorch also cannot span MPS and CUDA in one process
  group, so the Mac's GPU cannot join a training run.
- The correct framing is **platform, not training cluster**: the GPU node trains and serves;
  the Mac node runs services. That is how a real small cluster is actually used.
- The existing gloo-in-Docker scaling study stays, clearly labelled as the *mechanics*
  demonstration. It is not superseded by this — it shows something this cannot.

## Setup order (each step verifiable before the next)

### 1. Network prerequisites

- [ ] **Static IP or DHCP reservation for the PC.** k3s agents hold the server address; if
      DHCP moves it, every agent silently loses the cluster. This is the classic home-lab
      failure that surfaces a week later.
- [ ] Ports open between the machines:

  | port | direction | purpose |
  |---|---|---|
  | `6443/tcp` | agents → server | Kubernetes API |
  | `8472/udp` | both | Flannel VXLAN — pod-to-pod traffic |
  | `10250/tcp` | server → agents | kubelet: logs, exec, metrics |

### 2. Server on the PC

```bash
curl -sfL https://get.k3s.io | sh -
sudo cat /var/lib/rancher/k3s/server/node-token     # the agent join token
kubectl get nodes
```

### 3. GPU support on the PC

```bash
# NVIDIA driver + container toolkit, then tell containerd about the nvidia runtime
sudo nvidia-ctk runtime configure --runtime=containerd
sudo systemctl restart k3s
kubectl create -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/master/deployments/static/nvidia-device-plugin.yml
kubectl get nodes -o json | jq '.items[].status.capacity."nvidia.com/gpu"'   # expect "1"
```

Verify with a pod that *requests* the GPU and one that doesn't — the second must not see it.

### 4. Agent on the Mac — the step most likely to fail

macOS cannot be a Kubernetes node (nodes need Linux), so the agent runs inside the Colima
VM. **Colima defaults to NAT**, giving the VM an address unreachable from the LAN. The
agent's outbound connection to the server still works, so the node appears `Ready` — but the
server cannot reach kubelet on `:10250`, so `kubectl logs`, `kubectl exec`, and metrics all
fail, and cross-node pod traffic breaks. It looks half-working, which is worse than failing.

```bash
colima stop
colima start --cpu 6 --memory 10 --network-address    # vmnet: VM gets a LAN-reachable IP
colima ssh -- ip -4 addr show                          # confirm a 10.0.0.x address
colima ssh -- 'curl -sfL https://get.k3s.io | K3S_URL=https://<PC_IP>:6443 \
                 K3S_TOKEN=<token> sh -'
```

Verify from the PC, not the Mac: `kubectl logs` against a pod on the Mac node is the real
test — it exercises the return path that NAT breaks.

### 5. Architecture-aware scheduling

Both architectures in one cluster means every image must be multi-arch or explicitly pinned.

```yaml
nodeSelector:
  kubernetes.io/arch: amd64        # GPU workloads: the PC only
```

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t <img> --push .
```

Public images are usually multi-arch; anything built here is not unless buildx says so.
A pod stuck in `ImagePullBackOff` with `no matching manifest` is this, every time.

### 6. Slurm on top (the Soperator parallel)

Once the cluster is real, run slurmd as a DaemonSet and slurmctld as a Deployment, so Slurm
schedules *within* Kubernetes. That is exactly the architecture Nebius productizes — the HPC
scheduler users expect, on the container orchestration operators want.

## Verification

- [ ] `kubectl get nodes -o wide` shows both nodes `Ready`, with correct arch labels
- [ ] `kubectl logs` and `kubectl exec` work against a pod on the **Mac** node (the NAT test)
- [ ] A pod requesting `nvidia.com/gpu: 1` schedules only on the PC and sees the GPU
- [ ] A pod without the request cannot see the GPU
- [ ] A pod with `nodeSelector: arch=arm64` schedules only on the Mac
- [ ] Grafana shows both nodes' utilisation
