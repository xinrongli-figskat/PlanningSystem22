"""Single-file MHA I/O for bundled SimpleITK's Windows Unicode-path limitation."""
from contextlib import contextmanager
from pathlib import Path
import os
import shutil
import tempfile
import numpy as np
import SimpleITK as sitk


@contextmanager
def _ascii_scratch():
    # TemporaryDirectory owns and removes only its generated child directory.
    with tempfile.TemporaryDirectory(prefix="planning-mha-") as folder:
        native = folder
        if not native.isascii() and os.name == "nt":
            import ctypes
            buf = ctypes.create_unicode_buffer(32768)
            length = ctypes.windll.kernel32.GetShortPathNameW(native, buf, len(buf))
            if length and length < len(buf):
                native = buf.value
        if not native.isascii():
            raise ValueError("SimpleITK 2.1 on Windows requires an ASCII temporary directory; configure TEMP")
        yield Path(native)


def write_mha(image, path):
    """Write a self-contained MHA through an ASCII scratch path."""
    path = Path(path)
    if path.suffix.lower() != ".mha":
        raise ValueError("write_mha requires a single-file .mha path")
    with _ascii_scratch() as folder:
        temp = folder/"image.mha"
        sitk.WriteImage(image, str(temp), True)
        shutil.copyfile(str(temp), str(path))


def read_mha(path):
    """Read exported MHA using the same Unicode-safe transport."""
    path = Path(path)
    if path.suffix.lower() != ".mha":
        raise ValueError("read_mha requires a single-file .mha path")
    with _ascii_scratch() as folder:
        temp = folder/"image.mha"
        shutil.copyfile(str(path), str(temp))
        return sitk.ReadImage(str(temp))



def read_scalar_image(path):
    """Read a self-contained image and validate its three-dimensional physical axes."""
    if not path.is_file():
        raise ValueError("file unavailable: "+str(path))
    if str(path).isascii():
        im = sitk.ReadImage(str(path))
    else:
        with _ascii_scratch() as tmp:
            tmpfile = tmp/("image"+"".join(path.suffixes))
            shutil.copyfile(str(path), str(tmpfile))
            im = sitk.ReadImage(str(tmpfile))
    if im.GetDimension()!=3 or im.GetNumberOfComponentsPerPixel()!=1:
        raise ValueError("expected scalar 3D volume")
    if im.HasMetaDataKey("sform_code") and all(int(im.GetMetaData(k))==0 for k in ("qform_code","sform_code")):
        raise ValueError("NIfTI LPS orientation unknown")
    d = np.reshape(im.GetDirection(),(3,3))
    if not np.isfinite(im.GetOrigin()).all() or not np.allclose(d.T@d,np.eye(3),atol=1e-5):
        raise ValueError("invalid physical geometry")
    return im
