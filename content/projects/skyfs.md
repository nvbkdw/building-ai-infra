---
title: "skyfs"
description: "A POSIX filesystem in Rust whose durable copy lives in blob storage (S3, Cloudflare R2). Mounts in seconds at any volume size, fetches file contents on demand, and records every change in a write-ahead log in the bucket, so random writes, renames, and hard links work and the volume stays crash-consistent."
summary: "POSIX filesystem on blob storage, backed by a write-ahead log, in Rust"
tags: ["rust", "filesystem", "fuse", "object-storage"]
externalUrl: "https://github.com/DumbAI/skyfs"
weight: 9
hidemeta: true
---

A POSIX filesystem whose durable copy lives in blob storage (S3, Cloudflare R2, and other S3-compatible stores), written in Rust. One writer at a time mounts a volume: with FUSE on Linux on any cloud, or on a Mac through the system's own NFS client.

```sh
skyfs create --store s3://bucket/tenant --region us-east-2   # prints the volume id
skyfs mount --store s3://bucket/tenant --volume <id> --cache-dir /var/cache/skyfs \
  --replication async --max-lag 1s /mnt/data
```

## Key Features

- **Fast mount at any size** — only metadata is downloaded, so every file is listed and `stat`-able at once; contents are fetched by range on first read, verified, and cached on local disk
- **Full POSIX writes** — random and partial writes, appends, truncate, renames, hard links, symlinks, chmod/chown, and xattrs, the operations [mountpoint-s3](https://github.com/awslabs/mountpoint-s3) refuses; each one is a small log record, never a rewrite of existing objects
- **Crash-consistent** — after any crash the volume is the result of a prefix of the operations, never a mixture; replaying the log from the bucket alone restores the latest state or any retained earlier one
- **Publish and clone** — seal a cleanly unmounted volume as a read-only copy, then clone it by copying metadata only; the data stays in the sealed volume
- **No control plane** — a daemon or Kubernetes sidecar that needs only the bucket, authenticating with OIDC workload identity (a service-account token exchanged at STS for an hour-long credential scoped to the volume) or with static keys for stores without federation, such as R2
- **macOS without a kernel extension** — skyfs serves the volume over NFSv3 on localhost and mounts it with `mount_nfs` as your user, with no macFUSE to install
- **Single writer, enforced** — if two machines mount the same volume, the newer one fences the older through the log, so the volume never forks

## Architecture

Every operation is appended to an immutable write-ahead log of segments in blob storage, replicated synchronously or asynchronously (`--replication sync|async`). While the volume is mounted, skyfs folds the log into a new snapshot in the background and on shutdown, and the snapshot's manifest becomes the restore pointer. The bucket therefore holds a snapshot plus a short log, and a mount replays only minutes of it.

The code is split into crates whose dependencies point one way: the log format (no I/O), the POSIX state machine on SQLite (which is also the snapshot format), the object store client and chunk cache, the platform-independent volume engine, and the CLI with the FUSE and NFS adapters.

## Testing

Through FUSE on Linux, skyfs passes the full pjdfstest suite (8,798 tests) and the xfstests `quick` group (650 tests, with 12 justified exclusions). Fault injection covers every bucket mutation, every point of recovery, and every torn byte of the local WAL.

**Tech stack**: Rust, FUSE, NFSv3, SQLite, Protocol Buffers, S3 / R2

[Design doc](https://github.com/DumbAI/skyfs/blob/main/docs/design.md) · [View on GitHub](https://github.com/DumbAI/skyfs)
