"""Test for serialization, via buffer protocol"""

import ctypes
from copy import copy

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)

import treelite
from treelite.core import _LIB, _check_call
from treelite.model import _numpy2pybuffer, _pybuffer2numpy, _TreelitePyBufferFrame
from treelite.util import c_array


class _BufferBackedModel(treelite.Model):
    """A model that keeps its borrowed arrays alive."""

    def __init__(self, handle: ctypes.c_void_p, frames: list[_TreelitePyBufferFrame]):
        super().__init__(handle=handle)
        self._buffer_frames = frames


def treelite_deserialize(frames: list[_TreelitePyBufferFrame]) -> treelite.Model:
    """Deserialize a model from PyBuffer frames"""
    handle = ctypes.c_void_p()
    _check_call(
        _LIB.TreeliteDeserializeModelFromPyBuffer(
            c_array(_TreelitePyBufferFrame, frames),
            ctypes.c_size_t(len(frames)),
            ctypes.byref(handle),
        )
    )
    return _BufferBackedModel(handle, frames)


def treelite_serialize(
    model: treelite.Model,
) -> list[_TreelitePyBufferFrame]:
    """Serialize a model to PyBuffer frames"""
    frames = ctypes.POINTER(_TreelitePyBufferFrame)()
    n_frames = ctypes.c_size_t()
    _check_call(
        _LIB.TreeliteSerializeModelToPyBuffer(
            model.handle,
            ctypes.byref(frames),
            ctypes.byref(n_frames),
        )
    )
    return [
        _TreelitePyBufferFrame.from_buffer_copy(frames[i])
        for i in range(n_frames.value)
    ]


@pytest.mark.parametrize(
    "clazz", [RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier]
)
def test_serialize_as_buffer(clazz):
    """Test whether Treelite objects can be serialized to a buffer"""
    X, y = load_iris(return_X_y=True)
    params = {"max_depth": 5, "random_state": 0, "n_estimators": 10}
    if clazz == GradientBoostingClassifier:
        params["init"] = "zero"
    clf = clazz(**params)
    clf.fit(X, y)
    expected_prob = clf.predict_proba(X).reshape((X.shape[0], 1, -1))

    # Prediction should be correct after a round-trip
    tl_model = treelite.sklearn.import_model(clf)
    frames = treelite_serialize(tl_model)
    tl_model2 = treelite_deserialize(frames)
    out_prob = treelite.gtil.predict(tl_model2, X)
    np.testing.assert_almost_equal(out_prob, expected_prob, decimal=5)

    # The round-trip serialization preserves frame metadata and values.
    frames2 = treelite_serialize(tl_model2)
    assert len(frames) == len(frames2)
    for x, y in zip(frames, frames2):
        assert x.nitem == y.nitem
        assert x.itemsize == y.itemsize
        assert x.format == y.format
        if x.nitem > 1 and x.format != b"=c":
            # Deserialization copies scalars/strings and borrows array buffers.
            # Check that arrays with more than one element share the original buffer.
            assert x.buf == y.buf
        np.testing.assert_array_equal(_pybuffer2numpy(x), _pybuffer2numpy(y))
