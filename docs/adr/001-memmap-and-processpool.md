# ADR-001: Memory-Mapped Wafer Storage & Span-Based ProcessPoolExecutor

- **Status:** Accepted
- **Context:** WM-811K contains ~173k labelled wafer maps (~2.1 GB as `uint8 [N, 3, 64, 64]`). Loading the entire array as float32 into RAM exceeds 8 GB and incurs heavy multiprocessing pickling overhead.
- **Decision:** Persist wafer maps once to `data/processed/wafer_maps.npy` via `np.lib.format.open_memmap(..., dtype=np.uint8)`. Stream single samples in `MemmapWaferDataset.__getitem__` and pass only `(memmap_path, (start, end))` spans to `ProcessPoolExecutor` workers for polar extraction.
- **Consequences:** Peak RSS stays under 1 GB during scoring and polar feature extraction achieves clean multi-core speed-up with zero IPC array pickling.
