# Supplementary release: extracted/adapted from the supplied source snapshot.
# Packaging changes are documented in docs/CHANGES.md; see THIRD_PARTY_NOTICES.md.
"""
Model modules.
"""

__all__ = ["TextToImageRenderer", "OCRVisionEncoder", "CoTCompressor"]


def __getattr__(name):
    # Allow renderer inspection without importing the GPU model dependencies.
    from importlib import import_module

    modules = {
        "TextToImageRenderer": ".text_to_image",
        "OCRVisionEncoder": ".ocr_wrapper",
        "CoTCompressor": ".cot_compressor",
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
