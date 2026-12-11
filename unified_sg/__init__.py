"""One shared encoder for tracking, relations and naming.

M0 (this commit): the shared scene encoder and the per-object token builder.
The backbone is RelateAnything's own DINOv3 ViT-S+/16, which RelateAnything fine-tuned, so its relation head keeps
working on the same features. See unified_sg/README.md.
"""
