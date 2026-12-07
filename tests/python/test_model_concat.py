"""Tests for model concatenation"""

import json

import numpy as np
import pytest

import treelite
from treelite.model_builder import (
    Metadata,
    ModelBuilder,
    PostProcessorFunc,
    TreeAnnotation,
)


@pytest.mark.parametrize("average_tree_output", [False, True])
def test_model_concat_with_tree_stump(average_tree_output):
    """Test model concatenation with a tree stump"""
    num_model_objs = 5

    def make_tree_stump():
        builder = ModelBuilder(
            threshold_type="float32",
            leaf_output_type="float32",
            metadata=Metadata(
                num_feature=2,
                task_type="kRegressor",
                average_tree_output=average_tree_output,
                num_target=1,
                num_class=[1],
                leaf_vector_shape=[1, 1],
            ),
            tree_annotation=TreeAnnotation(num_tree=1, target_id=[0], class_id=[0]),
            postprocessor=PostProcessorFunc(name="identity"),
            base_scores=[0.0],
        )
        builder.start_tree()
        builder.start_node(0)
        builder.numerical_test(
            feature_id=0,
            threshold=0.0,
            default_left=True,
            opname="<",
            left_child_key=1,
            right_child_key=2,
        )
        builder.end_node()
        builder.start_node(1)
        builder.leaf(1.0)
        builder.end_node()
        builder.start_node(2)
        builder.leaf(2.0)
        builder.end_node()
        builder.end_tree()
        return builder.commit()

    model_objs = [make_tree_stump() for _ in range(num_model_objs)]
    concatenated_model = treelite.Model.concatenate(model_objs)

    X = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    pred = treelite.gtil.predict(concatenated_model, X)
    expected_pred = sum(treelite.gtil.predict(obj, X) for obj in model_objs)
    if average_tree_output:
        expected_pred /= len(model_objs)
    np.testing.assert_almost_equal(pred, expected_pred)

    ref_tree_stump = make_tree_stump()
    ref_tree_stump_json = json.loads(ref_tree_stump.dump_as_json(pretty_print=False))
    concatenated_model_json = json.loads(
        concatenated_model.dump_as_json(pretty_print=False)
    )
    for attr in [
        "num_feature",
        "task_type",
        "average_tree_output",
        "num_target",
        "num_class",
        "leaf_vector_shape",
        "postprocessor",
    ]:
        assert ref_tree_stump_json[attr] == concatenated_model_json[attr]
    for attr in ["target_id", "class_id"]:
        assert (
            ref_tree_stump_json[attr] * num_model_objs == concatenated_model_json[attr]
        )
    for tree in concatenated_model_json["trees"]:
        assert ref_tree_stump_json["trees"][0] == tree


def test_model_concat_with_mismatched_tree_types():
    """Test model concatenation with a tree stump"""

    def make_tree_stump(*, threshold_type, leaf_output_type):
        builder = ModelBuilder(
            threshold_type=threshold_type,
            leaf_output_type=leaf_output_type,
            metadata=Metadata(
                num_feature=2,
                task_type="kBinaryClf",
                average_tree_output=False,
                num_target=1,
                num_class=[1],
                leaf_vector_shape=[1, 1],
            ),
            tree_annotation=TreeAnnotation(num_tree=1, target_id=[0], class_id=[0]),
            postprocessor=PostProcessorFunc(name="sigmoid"),
            base_scores=[0.0],
        )
        builder.start_tree()
        builder.start_node(0)
        builder.numerical_test(
            feature_id=0,
            threshold=0.0,
            default_left=True,
            opname="<",
            left_child_key=1,
            right_child_key=2,
        )
        builder.end_node()
        builder.start_node(1)
        builder.leaf(1.0)
        builder.end_node()
        builder.start_node(2)
        builder.leaf(2.0)
        builder.end_node()
        builder.end_tree()
        return builder.commit()

    model_objs = [
        make_tree_stump(threshold_type="float32", leaf_output_type="float32"),
        make_tree_stump(threshold_type="float64", leaf_output_type="float64"),
    ]
    with pytest.raises(
        treelite.TreeliteError,
        match=r"Model object .* has a different type than the first model object",
    ):
        treelite.Model.concatenate(model_objs)


def test_model_concat_preserves_impurity():
    """Concatenation preserves impurity values and their presence masks."""
    sklearn_ensemble = pytest.importorskip("sklearn.ensemble")
    X = np.arange(12, dtype=np.float64).reshape(-1, 1)
    models = []
    for seed, num_trees in [(0, 2), (1, 3)]:
        forest = sklearn_ensemble.RandomForestRegressor(
            n_estimators=num_trees, max_depth=3, random_state=seed
        ).fit(X, X.ravel() ** 2)
        model = treelite.sklearn.import_model(forest)
        for tree_id, estimator in enumerate(forest.estimators_):
            accessor = model.get_tree_accessor(tree_id)
            np.testing.assert_array_equal(
                accessor.get_field("impurity"), estimator.tree_.impurity
            )
            np.testing.assert_array_equal(
                accessor.get_field("impurity_present"),
                np.ones(estimator.tree_.node_count, dtype=np.uint8),
            )
        models.append(model)

    accessor = models[0].get_tree_accessor(0)
    present = accessor.get_field("impurity_present").copy()
    present[::2] = 0
    accessor.set_field("impurity_present", present)

    concatenated = treelite.Model.concatenate(models)
    assert concatenated.num_tree == sum(model.num_tree for model in models)
    output_tree_id = 0
    for model in models:
        for tree_id in range(model.num_tree):
            source = model.get_tree_accessor(tree_id)
            result = concatenated.get_tree_accessor(output_tree_id)
            for field in ("impurity", "impurity_present"):
                np.testing.assert_array_equal(
                    result.get_field(field), source.get_field(field)
                )
            output_tree_id += 1
