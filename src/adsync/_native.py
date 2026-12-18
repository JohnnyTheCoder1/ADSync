"""Optional CPU kernels shared by alignment and rendering."""

import logging
import os


def _load():
    if os.environ.get("ADSYNC_NATIVE", "").strip().lower() in {"0", "off", "false"}:
        return None
    try:
        import adsync_native
        if (getattr(adsync_native, "API_VERSION", None) != 1
                or not all(hasattr(adsync_native, name) for name in
                           ("normalize", "spectral_peaks", "render_warp", "render_linear"))):
            raise ImportError("incompatible adsync-native version")
    except (ImportError, OSError) as exc:
        if not isinstance(exc, ModuleNotFoundError) or exc.name != "adsync_native":
            logging.getLogger("adsync").warning("Rust extension unavailable: %s", exc)
        return None
    return adsync_native


kernels = _load()
