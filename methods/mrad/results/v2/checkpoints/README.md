# Checkpoints & Memory Banks (Binary Weights Hosting)

Binary `.pth` and `.pt` files are hosted on Hugging Face and Google Drive to keep GitHub lightweight. All training histories (`history.json`), SHA-256 provenance sidecars (`*.meta.json`), and memory bank counts (`counts_*.json`) are archived directly in this folder.

- **Week 12 Final Weights (`8 x *_final.pth`, 172.4 MB) & Official/Aux Memory Banks (`.pt`, 58.3 MB):** https://huggingface.co/Ahmed03Ayman/mrad-clip-v2
- **Phase 1 Trained Weights (VisA -> MVTec, 341 MB):** https://huggingface.co/ezzkeleg/mrad-visa-to-mvtec
- **CLIP Backbone (`ViT-L-14-336px.pt`):** Auto-downloaded on first GPU run via `src_v2/env_utils.py`.

