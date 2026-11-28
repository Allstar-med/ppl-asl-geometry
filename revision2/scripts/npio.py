"""Dependency-free (numpy only) readers for NIfTI-1 (.nii/.nii.gz) and NRRD (.nrrd/.seg.nrrd),
plus nearest-neighbour resampling of a label volume onto a reference grid in LPS world space.

Arrays are returned in z,y,x order (matching SimpleITK.GetArrayFromImage).
Affines map (i,j,k) = (x,y,z) voxel index -> LPS world mm, like ITK.
"""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

_NIFTI_DT = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64,
             256: np.int8, 512: np.uint16, 768: np.uint32}


def _open(path):
    path = str(path)
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


def read_nifti(path):
    with _open(path) as f:
        raw = f.read()
    endian = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    dim = struct.unpack(endian + "8h", raw[40:56])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    vox_offset = int(struct.unpack(endian + "f", raw[108:112])[0])
    scl_slope, scl_inter = struct.unpack(endian + "2f", raw[112:120])
    qform_code, sform_code = struct.unpack(endian + "2h", raw[252:256])
    nx, ny, nz = dim[1:4]
    if sform_code > 0:
        srow = np.array(struct.unpack(endian + "12f", raw[280:328]), float).reshape(3, 4)
        ras = np.vstack([srow, [0, 0, 0, 1]])
    else:  # qform
        b, c, d = struct.unpack(endian + "3f", raw[256:268])
        qx, qy, qz = struct.unpack(endian + "3f", raw[268:280])
        a = np.sqrt(max(0.0, 1.0 - (b * b + c * c + d * d)))
        R = np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                      [2*(b*c+a*d), a*a+c*c-b*b-d*d, 2*(c*d-a*b)],
                      [2*(b*d-a*c), 2*(c*d+a*b), a*a+d*d-c*c-b*b]])
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        ras = np.eye(4)
        ras[:3, :3] = R * np.array([pixdim[1], pixdim[2], pixdim[3] * qfac])
        ras[:3, 3] = (qx, qy, qz)
    lps = np.diag([-1, -1, 1, 1]) @ ras
    dt = np.dtype(_NIFTI_DT[datatype]).newbyteorder(endian)
    data = np.frombuffer(raw, dtype=dt, count=nx * ny * nz, offset=vox_offset)
    arr = data.reshape((nz, ny, nx))  # Fortran x-fastest -> z,y,x C-order
    if scl_slope not in (0.0, 1.0) or scl_inter != 0.0:
        if not np.isnan(scl_slope) and scl_slope != 0:
            arr = arr.astype(np.float32) * scl_slope + scl_inter
    return np.ascontiguousarray(arr), lps


def read_nrrd(path):
    with open(path, "rb") as f:
        raw = f.read()
    sep = raw.find(b"\n\n")
    header_txt = raw[:sep].decode("latin-1").splitlines()
    body = raw[sep + 2:]
    h, kv = {}, {}
    for line in header_txt[1:]:
        if line.startswith("#"):
            continue
        if ":=" in line:
            k, v = line.split(":=", 1)
            kv[k] = v
        elif ":" in line:
            k, v = line.split(":", 1)
            h[k.strip().lower()] = v.strip()
    sizes = [int(s) for s in h["sizes"].split()]
    types = {"unsigned char": np.uint8, "uchar": np.uint8, "uint8": np.uint8,
             "short": np.int16, "int16": np.int16, "unsigned short": np.uint16, "ushort": np.uint16,
             "int": np.int32, "int32": np.int32, "float": np.float32, "double": np.float64,
             "signed char": np.int8, "char": np.int8, "int8": np.int8}
    dt = np.dtype(types[h["type"]])
    if dt.itemsize > 1:
        dt = dt.newbyteorder("<" if h.get("endian", "little") == "little" else ">")
    enc = h.get("encoding", "raw")
    if enc in ("gzip", "gz"):
        body = gzip.decompress(body)
    elif enc != "raw":
        raise ValueError(f"unsupported NRRD encoding {enc}")
    data = np.frombuffer(body, dtype=dt, count=int(np.prod(sizes)))
    arr = data.reshape(sizes[::-1])  # fastest axis first in file
    # space directions; a 'none' entry marks a non-spatial (layer) axis
    dirs_txt = h["space directions"].split()
    vecs, nonspatial = [], []
    for ax, tok in enumerate(dirs_txt):
        if tok == "none":
            nonspatial.append(ax)
        else:
            vecs.append([float(v) for v in tok.strip("()").split(",")])
    D = np.array(vecs, float).T  # columns = axis direction*spacing
    origin = np.array([float(v) for v in h["space origin"].strip("()").split(",")])
    space = h.get("space", "left-posterior-superior").lower()
    flip = np.ones(3)
    if space in ("right-anterior-superior", "ras"):
        flip = np.array([-1, -1, 1.0])
    elif space not in ("left-posterior-superior", "lps"):
        raise ValueError(f"unsupported NRRD space {space}")
    aff = np.eye(4)
    aff[:3, :3] = flip[:, None] * D
    aff[:3, 3] = flip * origin
    if nonspatial:  # multi-layer seg: move layer axis to front -> (L, z, y, x)
        layer_axis_c = len(sizes) - 1 - nonspatial[0]
        arr = np.moveaxis(arr, layer_axis_c, 0)
    segments = {}
    i = 0
    while f"Segment{i}_Name" in kv or i < 64:
        if f"Segment{i}_Name" in kv:
            if kv[f"Segment{i}_Name"] in segments:
                raise ValueError(f"Ambiguous duplicate segment name in {Path(path).name}")
            segments[kv[f"Segment{i}_Name"]] = dict(
                label=int(kv.get(f"Segment{i}_LabelValue", i + 1)),
                layer=int(kv.get(f"Segment{i}_Layer", 0)))
        i += 1
    return np.ascontiguousarray(arr), aff, segments, kv


def resample_nn(moving, moving_aff, ref_shape_zyx, ref_aff, fill=0):
    """Nearest-neighbour resample of `moving` (z,y,x) onto reference grid (identity world transform)."""
    M = np.linalg.inv(moving_aff) @ ref_aff  # ref ijk -> moving ijk
    nz, ny, nx = ref_shape_zyx
    out = np.full(ref_shape_zyx, fill, dtype=moving.dtype)
    A = M[:3, :3]
    if np.allclose(A - np.diag(np.diag(A)), 0, atol=1e-6):  # separable (axis-aligned)
        idx = []
        for ax, n in enumerate((nx, ny, nz)):
            idx.append(np.rint(A[ax, ax] * np.arange(n) + M[ax, 3]).astype(int))
        ix, iy, iz = idx
        mz, my, mx = moving.shape
        vz, vy, vx = (iz >= 0) & (iz < mz), (iy >= 0) & (iy < my), (ix >= 0) & (ix < mx)
        sub = moving[np.ix_(iz[vz], iy[vy], ix[vx])]
        out[np.ix_(np.where(vz)[0], np.where(vy)[0], np.where(vx)[0])] = sub
        return out
    # general case, slice by slice
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    for k in range(nz):
        pts = np.stack([ii.ravel(), jj.ravel(), np.full(ii.size, k), np.ones(ii.size)])
        m = np.rint(M @ pts).astype(int)
        ok = ((m[0] >= 0) & (m[0] < moving.shape[2]) & (m[1] >= 0) & (m[1] < moving.shape[1])
              & (m[2] >= 0) & (m[2] < moving.shape[0]))
        sl = out[k].ravel()
        sl[ok] = moving[m[2, ok], m[1, ok], m[0, ok]]
        out[k] = sl.reshape(ny, nx)
    return out


def spacing_zyx_from_aff(aff):
    s = np.linalg.norm(aff[:3, :3], axis=0)  # x,y,z
    return float(s[2]), float(s[1]), float(s[0])


def load_segment_on_ref(seg_path, name, ref_shape, ref_aff):
    if name is None:
        raise KeyError(f"no segment for this plane in {Path(seg_path).name}")
    arr, aff, segs, _ = read_nrrd(seg_path)
    if name not in segs:
        # tolerate stray whitespace / literal "\\n" around Slicer segment names (must stay unique)
        norm = lambda x: x.replace("\\n", "").strip()
        hits = [k for k in segs if norm(k) == norm(name)]
        if len(hits) != 1:
            raise KeyError(f"{name!r} not uniquely in {Path(seg_path).name}: {list(segs)}")
        name = hits[0]
    s = segs[name]
    vol = arr[s["layer"]] if arr.ndim == 4 else arr
    mask = (vol == s["label"]).astype(np.uint8)
    return resample_nn(mask, aff, ref_shape, ref_aff).astype(bool)


def split_planes(segment_names):
    """Map the two manifest segment names to (HR, SR) by anatomical name, not by file order."""
    names = segment_names.split("|")
    def plane(n):
        k = n.replace("\\n", "").strip().lower()
        if "splen" in k or k.startswith("sr"):
            return "SR"
        if "hepat" in k or k.startswith("hr") or k.startswith("lr"):
            return "HR"
        return None
    out = {}
    for n in names:
        p = plane(n)
        if p and p not in out:
            out[p] = n
    return out.get("HR"), out.get("SR")
