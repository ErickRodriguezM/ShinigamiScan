"""The chunk-halving retry in segment_array must recognise CPU and GPU out-of-memory errors even when MONAI wraps them."""
from musclecode.mm_inmemory import _is_oom


def _wrapped(inner):
    try:
        try:
            raise inner
        except Exception as e:
            raise RuntimeError("applying transform <Spacingd.inverse>") from e
    except Exception as e2:
        try:
            raise RuntimeError("applying transform <Invertd>") from e2
        except Exception as e3:
            return e3


def test_cpu_allocator_message_is_oom():
    assert _is_oom(_wrapped(RuntimeError("[enforce fail at alloc_cpu.cpp:114] data. DefaultCPUAllocator: not enough memory: you tried to allocate 4942135296 bytes.")))


def test_cuda_message_is_oom():
    assert _is_oom(_wrapped(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")))
    assert _is_oom(MemoryError())


def test_other_errors_are_not_oom():
    assert not _is_oom(_wrapped(ValueError("bad affine")))


def test_retry_after_oom_inside_inverse_matches_a_smaller_chunk_run(cfg):
    """Needs the musclemap env. An OOM inside MONAI's inverse used to leave tracing off and the retry crashed."""
    import pytest
    pytest.importorskip("torch"); pytest.importorskip("monai")
    import monai.transforms.spatial.array as A
    from musclecode import mm_inmemory as mm
    from musclecode.synth_dicom import make_case
    c = make_case(cfg, "TTN", seed=1)
    ref = mm.segment_array(c.volume, c.spacing, "wholebody", chunk=12)
    orig, n = A.SpatialResample.__call__, {"k": 0}

    def boom(self, *a, **k):
        if not self.tracing and n["k"] == 0:
            n["k"] = 1
            raise RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1 bytes.")
        return orig(self, *a, **k)
    A.SpatialResample.__call__ = boom
    try:
        out = mm.segment_array(c.volume, c.spacing, "wholebody", chunk=24)
    finally:
        A.SpatialResample.__call__ = orig
    assert n["k"] == 1 and (out == ref).all()
