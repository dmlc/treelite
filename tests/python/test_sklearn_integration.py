"""Tests for scikit-learn integration"""

import numpy as np
import pytest
from packaging.version import parse as parse_version

import treelite

try:
    from hypothesis import assume, given, settings
    from hypothesis.strategies import data as hypothesis_callback
    from hypothesis.strategies import floats, integers, just, sampled_from
except ImportError:
    pytest.skip("hypothesis not installed; skipping", allow_module_level=True)

try:
    from sklearn import __version__ as sklearn_version
    from sklearn.datasets import make_classification
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        IsolationForest,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.utils import shuffle
except ImportError:
    pytest.skip("scikit-learn not installed; skipping", allow_module_level=True)

try:
    import pandas as pd
except ImportError:
    pytest.skip("Pandas required", allow_module_level=True)


from .hypothesis_util import (
    standard_classification_datasets,
    standard_regression_datasets,
    standard_settings,
)
from .util import to_categorical


@pytest.mark.parametrize(
    "estimator",
    [
        RandomForestRegressor(
            n_estimators=1, max_depth=2, bootstrap=False, random_state=0
        ),
        GradientBoostingRegressor(n_estimators=1, max_depth=2, random_state=0),
    ],
)
def test_skl_weighted_split_gain(estimator):
    """Imported splits store the root-normalized weighted impurity decrease."""
    X = np.arange(4).reshape(-1, 1)
    estimator.fit(X, [0, 0, 1, 2], sample_weight=[1, 1, 1, 0.5])
    tree = np.asarray(estimator.estimators_).flat[0].tree_
    model = treelite.sklearn.import_model(estimator)
    accessor = model.get_tree_accessor(0)

    split = tree.children_left != -1
    weighted_impurity = tree.weighted_n_node_samples * tree.impurity
    expected = (
        weighted_impurity[split]
        - weighted_impurity[tree.children_left[split]]
        - weighted_impurity[tree.children_right[split]]
    ) / tree.weighted_n_node_samples[0]
    np.testing.assert_array_equal(accessor.get_field("gain_present"), split)
    np.testing.assert_allclose(accessor.get_field("gain")[split], expected)


def _assert_skl_impurity(estimator, model):
    estimators = np.asarray(estimator.estimators_).ravel()
    assert model.num_tree == estimators.size
    for tree_id, sub_estimator in enumerate(estimators):
        tree = sub_estimator.tree_
        accessor = model.get_tree_accessor(tree_id)
        np.testing.assert_array_equal(accessor.get_field("impurity"), tree.impurity)


@given(
    clazz=sampled_from(
        [
            RandomForestRegressor,
            ExtraTreesRegressor,
            GradientBoostingRegressor,
            HistGradientBoostingRegressor,
        ]
    ),
    n_estimators=integers(min_value=5, max_value=10),
    callback=hypothesis_callback(),
)
@settings(**standard_settings())
def test_skl_regressor(clazz, n_estimators, callback):
    """Scikit-learn regressor"""
    if clazz in [RandomForestRegressor, ExtraTreesRegressor]:
        n_targets = callback.draw(integers(min_value=1, max_value=3))
    else:
        n_targets = callback.draw(just(1))
    X, y = callback.draw(standard_regression_datasets(n_targets=just(n_targets)))
    kwargs = {"max_depth": 8, "random_state": 0}
    if clazz == HistGradientBoostingRegressor:
        kwargs["max_iter"] = n_estimators
    else:
        kwargs["n_estimators"] = n_estimators
    if clazz in [GradientBoostingRegressor, HistGradientBoostingRegressor]:
        kwargs["learning_rate"] = callback.draw(floats(min_value=0.01, max_value=1.0))
    else:
        kwargs["n_jobs"] = -1
    if clazz == GradientBoostingClassifier:
        kwargs["init"] = callback.draw(
            sampled_from([None, DummyRegressor(strategy="mean"), "zero"])
        )
    clf = clazz(**kwargs)
    clf.fit(X, y)

    tl_model = treelite.sklearn.import_model(clf)
    if clazz != HistGradientBoostingRegressor:
        _assert_skl_impurity(clf, tl_model)

    out_pred = treelite.gtil.predict(tl_model, X)
    if n_targets > 1:
        expected_pred = clf.predict(X)[:, :, np.newaxis]
    else:
        expected_pred = clf.predict(X).reshape((X.shape[0], 1, -1))
    np.testing.assert_almost_equal(out_pred, expected_pred, decimal=3)


@pytest.mark.parametrize("loss", ["poisson", "gamma"])
def test_skl_hist_gradient_boosting_regressor_log_link(loss):
    """Scikit-learn HistGradientBoostingRegressor with a log-link loss"""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 4))
    y = np.exp(X[:, 0] - 0.5 * X[:, 1]) + rng.uniform(0.1, 0.5, size=200)
    clf = HistGradientBoostingRegressor(loss=loss, max_iter=10, random_state=0)
    clf.fit(X, y)

    tl_model = treelite.sklearn.import_model(clf)
    out_pred = treelite.gtil.predict(tl_model, X)
    expected_pred = clf.predict(X).reshape((X.shape[0], 1, -1))
    np.testing.assert_almost_equal(out_pred, expected_pred, decimal=5)


@given(
    clazz=sampled_from(
        [
            RandomForestClassifier,
            ExtraTreesClassifier,
            GradientBoostingClassifier,
            HistGradientBoostingClassifier,
        ]
    ),
    dataset=standard_classification_datasets(
        n_classes=integers(min_value=2, max_value=5),
    ),
    n_estimators=integers(min_value=3, max_value=10),
    callback=hypothesis_callback(),
)
@settings(**standard_settings())
def test_skl_classifier(clazz, dataset, n_estimators, callback):
    """Scikit-learn classifier"""
    X, y = dataset
    n_classes = len(np.unique(y))
    kwargs = {"max_depth": 8, "random_state": 0}
    if clazz == HistGradientBoostingClassifier:
        kwargs["max_iter"] = n_estimators
    else:
        kwargs["n_estimators"] = n_estimators
    if clazz in [GradientBoostingClassifier, HistGradientBoostingClassifier]:
        kwargs["learning_rate"] = callback.draw(floats(min_value=0.01, max_value=1.0))
    else:
        kwargs["n_jobs"] = -1
    if clazz == GradientBoostingClassifier:
        kwargs["init"] = callback.draw(
            sampled_from([None, DummyClassifier(strategy="prior"), "zero"])
        )
    clf = clazz(**kwargs)
    clf.fit(X, y)

    tl_model = treelite.sklearn.import_model(clf)
    if clazz != HistGradientBoostingClassifier:
        _assert_skl_impurity(clf, tl_model)

    if clazz == GradientBoostingClassifier and kwargs["init"] == "zero":
        base_scores = tl_model.get_header_accessor().get_field("base_scores")
        expected_base_scores_shape = (clf.n_classes_ if clf.n_classes_ > 2 else 1,)
        assert base_scores.shape == expected_base_scores_shape
        np.testing.assert_equal(base_scores, np.zeros(expected_base_scores_shape))

    out_prob = treelite.gtil.predict(tl_model, X)
    expected_prob = clf.predict_proba(X)[:, np.newaxis, :]
    if (
        clazz in [GradientBoostingClassifier, HistGradientBoostingClassifier]
        and n_classes == 2
    ):
        expected_prob = expected_prob[:, :, 1:]
    np.testing.assert_almost_equal(out_prob, expected_prob, decimal=5)


@pytest.mark.parametrize("n_classes", [1, 2, 3])
def test_gradient_boosting_scalar_trees(n_classes):
    """Keep scalar leaves in stage/class order, including the learning rate."""
    X = np.arange(24, dtype=np.float32).reshape(-1, 1)
    weights = np.linspace(1.0, 2.0, len(X))
    if n_classes == 1:
        estimator = GradientBoostingRegressor
        y = X[:, 0] + 10
    else:
        estimator = GradientBoostingClassifier
        y = np.arange(len(X)) % n_classes
    clf = estimator(n_estimators=3, max_depth=2, learning_rate=0.25, random_state=0)
    clf.fit(X, y, sample_weight=weights)
    model = treelite.sklearn.import_model(clf)

    trees = clf.estimators_.ravel()
    header = model.get_header_accessor()
    width = clf.estimators_.shape[1]
    np.testing.assert_array_equal(
        header.get_field("class_id"), np.arange(len(trees)) % width
    )
    np.testing.assert_array_equal(header.get_field("leaf_vector_shape"), [1, 1])
    expected = np.column_stack([tree.predict(X) for tree in trees]) * clf.learning_rate
    np.testing.assert_allclose(
        treelite.gtil.predict_per_tree(model, X)[:, :, 0], expected
    )
    margin = clf.predict(X) if n_classes == 1 else clf.decision_function(X)
    np.testing.assert_allclose(
        treelite.gtil.predict(model, X, pred_margin=True)[:, 0, :],
        margin.reshape(len(X), width),
        atol=1e-6,
    )
    for i, tree in enumerate(trees):
        accessor = model.get_tree_accessor(i)
        np.testing.assert_array_equal(
            accessor.get_field("data_count"), tree.tree_.n_node_samples
        )
        np.testing.assert_array_equal(
            accessor.get_field("sum_hess"), tree.tree_.weighted_n_node_samples
        )
        np.testing.assert_array_equal(
            accessor.get_field("default_left"), tree.tree_.children_left != -1
        )


def test_gradient_boosting_single_leaf():
    """A constant tree has no split gain, and missing inputs still yield its leaf."""
    X = np.ones((4, 1), dtype=np.float32)
    clf = GradientBoostingRegressor(n_estimators=1, init="zero", random_state=0)
    clf.fit(X, [1, 2, 3, 4])
    model = treelite.sklearn.import_model(clf)
    accessor = model.get_tree_accessor(0)
    assert accessor.get_field("gain").size == 0
    assert accessor.get_field("gain_present").size == 0
    np.testing.assert_allclose(
        treelite.gtil.predict(model, np.full_like(X, np.nan)).ravel(), clf.predict(X)
    )


@pytest.mark.parametrize("feature", [-1, 1])
def test_gradient_boosting_rejects_invalid_split_feature(feature):
    X = np.arange(4).reshape(-1, 1)
    clf = GradientBoostingRegressor(n_estimators=1, random_state=0).fit(X, [0, 0, 1, 1])
    clf.estimators_[0, 0].tree_.feature[0] = feature
    with pytest.raises(treelite.TreeliteError):
        treelite.sklearn.import_model(clf)


@pytest.mark.parametrize("init", [None, "zero"])
def test_exponential_gradient_boosting_classifier(init):
    """Binary exponential loss uses twice the raw score in the logistic link."""
    X, y = make_classification(n_samples=80, weights=[0.7, 0.3], random_state=42)
    clf = GradientBoostingClassifier(
        loss="exponential", init=init, n_estimators=5, random_state=42
    ).fit(X, y)
    model = treelite.sklearn.import_model(clf)
    margin = treelite.gtil.predict(model, X, pred_margin=True).ravel()
    probability = treelite.gtil.predict(model, X).ravel()
    np.testing.assert_allclose(margin, clf.decision_function(X), atol=1e-6)
    np.testing.assert_allclose(probability, clf.predict_proba(X)[:, 1], atol=1e-6)


@given(
    n_classes=integers(min_value=3, max_value=5),
    n_estimators=integers(min_value=3, max_value=10),
)
@settings(**standard_settings())
def test_skl_multitarget_multiclass_rf(n_classes, n_estimators):
    """Scikit-learn RF classifier with multiple outputs and classes"""
    X, y1 = make_classification(
        n_samples=1000,
        n_features=100,
        n_informative=30,
        n_classes=n_classes,
        random_state=0,
    )
    y2 = shuffle(y1, random_state=1)
    y3 = shuffle(y1, random_state=2)

    y = np.vstack((y1, y2, y3)).T

    clf = RandomForestClassifier(
        max_depth=8, n_estimators=n_estimators, n_jobs=-1, random_state=4
    )
    clf.fit(X, y)

    tl_model = treelite.sklearn.import_model(clf)
    out_prob = treelite.gtil.predict(tl_model, X)
    expected_prob = np.transpose(clf.predict_proba(X), axes=(1, 0, 2))
    np.testing.assert_almost_equal(out_prob, expected_prob, decimal=5)


@given(dataset=standard_regression_datasets())
@settings(**standard_settings())
def test_skl_converter_iforest(dataset):
    """Scikit-learn isolation forest"""
    X, _ = dataset
    clf = IsolationForest(
        max_samples=64,
        n_estimators=10,
        n_jobs=-1,
        random_state=0,
    )
    clf.fit(X)
    tl_model = treelite.sklearn.import_model(clf)

    # 1. Compare raw anomaly scores
    np.testing.assert_almost_equal(
        -treelite.gtil.predict(tl_model, X),
        clf.score_samples(X).reshape((-1, 1, 1)),
    )

    # 2. Compare decision_function
    # (decision_function = score_samples - offset)
    offset = tl_model.attributes["sklearn_iforest_offset"]
    np.testing.assert_almost_equal(
        -treelite.gtil.predict(tl_model, X) - offset,
        clf.decision_function(X).reshape((-1, 1, 1)),
    )


@pytest.mark.parametrize("bootstrap", [True, False])
@pytest.mark.parametrize("use_sample_weights", [True, False])
def test_iforest_round_trip(bootstrap, use_sample_weights):
    """
    Ensure that Treelite preserve important attributes when importing
    and exporting isolation forests.
    """

    n_samples, n_outliers = 120, 40
    rng = np.random.RandomState(0)
    covariance = np.array([[0.5, -0.1], [0.7, 0.4]])
    cluster_1 = 0.4 * rng.randn(n_samples, 2) @ covariance + np.array([2, 2])
    cluster_2 = 0.3 * rng.randn(n_samples, 2) + np.array([-2, -2])
    outliers = rng.uniform(low=-4, high=4, size=(n_outliers, 2))

    X = np.concatenate([cluster_1, cluster_2, outliers])

    clf = IsolationForest(
        max_samples=100,
        n_estimators=25,
        n_jobs=-1,
        random_state=0,
        bootstrap=bootstrap,
    )
    if use_sample_weights:
        clf.fit(X, sample_weight=rng.uniform(low=0.2, high=0.8, size=(X.shape[0],)))
    else:
        clf.fit(X)
    tl_model = treelite.sklearn.import_model(clf)
    exported_model = treelite.sklearn.export_model(tl_model)
    assert type(exported_model) is type(clf)
    assert exported_model.n_estimators == len(clf.estimators_)
    assert len(clf.estimators_) == len(exported_model.estimators_)
    for old_tree, new_tree in zip(
        clf.estimators_, exported_model.estimators_, strict=True
    ):
        assert type(old_tree) is type(new_tree)
        np.testing.assert_array_equal(
            old_tree.tree_.n_node_samples, new_tree.tree_.n_node_samples
        )
        np.testing.assert_almost_equal(
            old_tree.tree_.weighted_n_node_samples,
            new_tree.tree_.weighted_n_node_samples,
            decimal=5,
        )
    np.testing.assert_almost_equal(clf.offset_, exported_model.offset_)
    np.testing.assert_almost_equal(clf.max_samples_, exported_model.max_samples_)

    expected_pred = clf.score_samples(X)
    out_pred = exported_model.score_samples(X)
    np.testing.assert_almost_equal(out_pred, expected_pred)

    expected_pred = clf.decision_function(X)
    out_pred = exported_model.decision_function(X)
    np.testing.assert_almost_equal(out_pred, expected_pred)


@given(
    dataset=standard_regression_datasets(),
    max_feat=floats(min_value=0.2, max_value=0.8),
)
@settings(**standard_settings())
def test_skl_converter_iforest_feature_subsampling(dataset, max_feat):
    """Scikit-learn isolation forest with feature subsampling"""
    X, _ = dataset
    clf = IsolationForest(
        max_samples=64,
        max_features=max_feat,
        n_estimators=10,
        n_jobs=-1,
        random_state=0,
    )
    clf.fit(X)
    expected_pred = -clf.score_samples(X).reshape((-1, 1, 1))

    tl_model = treelite.sklearn.import_model(clf)
    out_pred = treelite.gtil.predict(tl_model, X)

    np.testing.assert_almost_equal(out_pred, expected_pred, decimal=5)


@given(
    dataset=standard_classification_datasets(
        n_classes=integers(min_value=2, max_value=4),
    ),
    num_boost_round=integers(min_value=5, max_value=20),
    use_categorical=sampled_from([True, False]),
    callback=hypothesis_callback(),
)
@settings(**standard_settings())
def test_skl_hist_gradient_boosting_with_categorical(
    dataset, num_boost_round, use_categorical, callback
):
    """Scikit-learn HistGradientBoostingClassifier, with categorical splits"""
    X, y = dataset
    if use_categorical:
        n_categorical = callback.draw(sampled_from([3, 5, X.shape[1]]))
        assume(n_categorical <= X.shape[1])
        df, X_pred = to_categorical(X, n_categorical=n_categorical, invalid_frac=0.0)
        cat_col_bitmap = df.dtypes == "category"
        categorical_features = [
            i for i in range(len(cat_col_bitmap)) if cat_col_bitmap[i]
        ]
    else:
        df = pd.DataFrame(X)
        categorical_features = None
        X_pred = X.copy()

    clf = HistGradientBoostingClassifier(
        max_iter=num_boost_round,
        categorical_features=categorical_features,
        early_stopping=False,
        max_depth=8,
    )
    clf.fit(df, y)

    tl_model = treelite.sklearn.import_model(clf)
    out_pred = treelite.gtil.predict(tl_model, X_pred)
    expected_pred = clf.predict_proba(X_pred)[:, np.newaxis, 1:]
    np.testing.assert_almost_equal(out_pred, expected_pred, decimal=4)


@pytest.mark.skipif(
    parse_version(sklearn_version) < parse_version("1.4.0"),
    reason="Requires scikit-learn 1.4.0+",
)
def test_skl_hist_gradient_boosting_with_string_categorical():
    """Scikit-learn HistGradientBoostingClassifier, with string categorical features"""
    X = np.array([["Male", 1], ["Female", 3], ["Female", 2]])
    y = [0, 1, 1]
    clf = HistGradientBoostingClassifier(
        max_iter=1,
        categorical_features=[0, 1],
        early_stopping=False,
        max_depth=1,
    )
    clf.fit(X, y)

    with pytest.raises(
        NotImplementedError, match=r"String categories are not supported"
    ):
        _ = treelite.sklearn.import_model(clf)


@pytest.mark.parametrize("max_depth", [1, 3, None])
def test_skl_tree_depth(max_depth):
    """Preserve trained tree depths through import and export."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = rng.normal(size=100)
    original = RandomForestRegressor(
        n_estimators=3, max_depth=max_depth, random_state=0
    ).fit(X, y)
    expected_depths = [tree.get_depth() for tree in original.estimators_]

    model = treelite.sklearn.import_model(original)
    np.testing.assert_array_equal(model.get_tree_depth(), expected_depths)

    exported = treelite.sklearn.export_model(model)
    np.testing.assert_array_equal(
        [tree.get_depth() for tree in exported.estimators_], expected_depths
    )


def test_skl_impurity():
    """Preserve node impurity through import and export."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = rng.normal(size=100)
    original = RandomForestRegressor(
        n_estimators=3, max_depth=None, random_state=0
    ).fit(X, y)

    model = treelite.sklearn.import_model(original)
    _assert_skl_impurity(original, model)

    exported = treelite.sklearn.export_model(model)
    for original_tree, exported_tree in zip(
        original.estimators_, exported.estimators_, strict=True
    ):
        np.testing.assert_array_equal(
            exported_tree.tree_.impurity, original_tree.tree_.impurity
        )


@given(
    dataset=standard_regression_datasets(
        n_targets=integers(min_value=1, max_value=3),
    ),
    max_depth=integers(min_value=3, max_value=15),
    n_estimators=integers(min_value=5, max_value=10),
)
@settings(**standard_settings())
def test_skl_export_rf_regressor(dataset, max_depth, n_estimators):
    """Round trip with scikit-learn RF regressor"""
    X, y = dataset
    clf = RandomForestRegressor(
        max_depth=max_depth, random_state=0, n_estimators=n_estimators, n_jobs=-1
    )
    clf.fit(X, y)

    tl_model = treelite.sklearn.import_model(clf)
    clf2 = treelite.sklearn.export_model(tl_model)
    assert isinstance(clf2, RandomForestRegressor)
    np.testing.assert_almost_equal(clf2.predict(X), clf.predict(X))


@given(
    dataset=standard_classification_datasets(
        n_classes=integers(min_value=2, max_value=4),
    ),
    max_depth=integers(min_value=3, max_value=15),
    n_estimators=integers(min_value=5, max_value=10),
)
@settings(**standard_settings())
def test_skl_export_rf_classifier(dataset, max_depth, n_estimators):
    """Round trip with scikit-learn RF classifier"""
    X, y = dataset
    clf = RandomForestClassifier(
        max_depth=max_depth, random_state=0, n_estimators=n_estimators, n_jobs=-1
    )
    clf.fit(X, y)

    tl_model = treelite.sklearn.import_model(clf)
    clf2 = treelite.sklearn.export_model(tl_model)
    assert isinstance(clf2, RandomForestClassifier)
    np.testing.assert_almost_equal(clf2.predict_proba(X), clf.predict_proba(X))


@given(
    n_classes=integers(min_value=3, max_value=5),
    n_estimators=integers(min_value=3, max_value=10),
)
@settings(**standard_settings())
def test_skl_export_rf_multitarget_multiclass(n_classes, n_estimators):
    """Round trip with scikit-learn RF classifier, with multiple outputs and classes"""
    X, y1 = make_classification(
        n_samples=1000,
        n_features=100,
        n_informative=30,
        n_classes=n_classes,
        random_state=0,
    )
    y2 = shuffle(y1, random_state=1)
    y3 = shuffle(y1, random_state=2)

    y = np.vstack((y1, y2, y3)).T

    clf = RandomForestClassifier(
        max_depth=8, n_estimators=n_estimators, n_jobs=-1, random_state=4
    )
    clf.fit(X, y)

    tl_model = treelite.sklearn.import_model(clf)
    clf2 = treelite.sklearn.export_model(tl_model)
    assert isinstance(clf2, RandomForestClassifier)
    np.testing.assert_almost_equal(clf2.predict_proba(X), clf.predict_proba(X))


@given(
    dataset=standard_classification_datasets(
        n_classes=integers(min_value=2, max_value=4),
    ),
    n_estimators=integers(min_value=5, max_value=10),
)
@settings(**standard_settings())
def test_random_forest_classifier_round_trip(dataset, n_estimators):
    X, y = dataset
    clf = RandomForestClassifier(random_state=0, n_estimators=n_estimators, n_jobs=-1)
    clf.fit(X, y)

    tl_model = treelite.sklearn.import_model(clf)
    clf2 = treelite.sklearn.export_model(tl_model)

    assert type(clf) is type(clf2)
    assert clf2.n_estimators == len(clf.estimators_)
    assert len(clf.estimators_) == len(clf2.estimators_)

    np.testing.assert_array_equal(clf.classes_, clf2.classes_)
    for old_tree, new_tree in zip(clf.estimators_, clf2.estimators_, strict=True):
        assert type(old_tree) is type(new_tree)
        assert old_tree.n_classes_ == new_tree.n_classes_
        np.testing.assert_array_equal(
            old_tree.tree_.n_node_samples, new_tree.tree_.n_node_samples
        )
        np.testing.assert_array_equal(old_tree.classes_, new_tree.classes_)
