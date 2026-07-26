# Slurm cluster node — one image, two roles (controller or worker), chosen at runtime.
#
# Built from Debian's own slurm-wlm packages rather than a community image because almost
# all of those are amd64-only, and this runs on Apple silicon (arm64) under Colima.
#
# trixie, not bookworm, for a specific reason: bookworm ships Slurm 22.05, whose cgroup/v2
# plugin creates its slurmstepd scope over dbus/systemd. A container has neither, so slurmd
# dies at startup with "cannot connect to dbus system daemon" and there is no configuration
# that avoids it — `CgroupPlugin=disabled` did not exist until 23.11. trixie ships 24.11,
# where cgroups can simply be turned off. See docs/DECISIONS.md D5.
FROM debian:trixie-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        slurm-wlm slurm-wlm-basic-plugins munge \
        python3 python3-pip python3-venv \
        procps iproute2 iputils-ping less ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch. Docker on macOS has no GPU passthrough, so the distributed mechanics here
# run over gloo rather than NCCL — the rendezvous, rank/world-size wiring, gang scheduling
# and all-reduce are identical; only the transport differs.
# numpy is installed explicitly: the PyTorch CPU index does not carry it, and without it
# torch's object-collective path fails at runtime with "RuntimeError: Numpy is not
# available" — which surfaces as a rank exiting 1 and every other rank getting SIGTERM,
# i.e. it looks like anything but a missing dependency.
RUN pip3 install --break-system-packages --no-cache-dir numpy \
    && pip3 install --break-system-packages --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu torch

# A single shared munge key baked into the image so every container authenticates with the
# same credential. Fine for a disposable lab; in a real cluster the key is distributed as a
# secret and never lives in an image layer.
#
# The modes differ on purpose. /etc/munge and /var/lib/munge hold the key and must stay
# 0700. /run/munge holds the SOCKET and must be traversable (0755) by every user that talks
# to munged — slurmctld and slurmd run as SlurmUser=slurm, not as munge or root, so a 0700
# socket directory gives "Failed to access /run/munge/munge.socket.2: Permission denied".
RUN install -d -o munge -g munge -m 0700 /etc/munge /var/lib/munge /var/log/munge \
    && install -d -o munge -g munge -m 0755 /run/munge \
    && dd if=/dev/urandom bs=1 count=1024 of=/etc/munge/munge.key 2>/dev/null \
    && chown munge:munge /etc/munge/munge.key \
    && chmod 0400 /etc/munge/munge.key

# Slurm's own spool/log directories. slurmctld refuses to start without StateSaveLocation.
RUN install -d -o slurm -g slurm /var/spool/slurmctld /var/spool/slurmd /var/log/slurm \
    && install -d -m 0777 /shared

COPY slurm.conf cgroup.conf /etc/slurm/
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
