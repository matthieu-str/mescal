import pandas as pd
import pytest
from mescal import impact_assessment as ia
from mescal.normalization import restrict_lcia_metrics
from mescal.utils import impact_category_matches_method

NS = ('ecoinvent-3.9.1', 'EF v3.1', 'climate change', 'GWP100')
NO_NS = ('EF v3.1', 'climate change', 'GWP100')


@pytest.mark.parametrize('category, method, expected', [
    (NS, 'EF v3.1', True),  # bare name, namespaced category
    (NO_NS, 'EF v3.1', True),  # bare name, non-namespaced category
    (NS, ('ecoinvent-3.9.1', 'EF v3.1'), True),  # full tuple
    (NO_NS, ('EF v3.1',), True),
    (NS, 'IPCC 2021', False),
    (NS, ('ecoinvent-3.10.1', 'EF v3.1'), False),  # wrong namespace
])
def test_impact_category_matches_method(category, method, expected):
    assert impact_category_matches_method(category, method) is expected


def test_impact_category_matches_method_namespaced_flag():
    assert impact_category_matches_method(NS, 'EF v3.1', namespaced=True)
    assert not impact_category_matches_method(NS, 'EF v3.1', namespaced=False)
    assert impact_category_matches_method(NO_NS, 'EF v3.1', namespaced=False)
    assert not impact_category_matches_method(NO_NS, 'EF v3.1', namespaced=True)


@pytest.mark.parametrize('available, methods, expected', [
    ([NS, ('ecoinvent-3.9.1', 'IPCC 2021', 'climate change', 'GWP100')], ['EF v3.1'], [NS]),
    ([NO_NS, ('IPCC 2021', 'climate change', 'GWP100')], ['EF v3.1'], [NO_NS]),
    ([NS], [('ecoinvent-3.9.1', 'EF v3.1')], [NS]),
    ([NS, NO_NS], ['EF v3.1'], [NS]),  # namespaced methods take precedence
])
def test_get_impact_categories(monkeypatch, available, methods, expected):
    monkeypatch.setattr(ia.bd, 'methods', available)
    assert ia._get_impact_categories(methods) == expected


def test_get_impact_categories_missing_method(monkeypatch):
    monkeypatch.setattr(ia.bd, 'methods', [NS])
    with pytest.raises(ValueError):
        ia._get_impact_categories(['IPCC 2021'])


def test_restrict_lcia_metrics_with_and_without_namespace():
    df = pd.DataFrame({
        'Impact_category': [NS, NO_NS, ('ecoinvent-3.9.1', 'IPCC 2021', 'climate change', 'GWP100')],
        'Value': [1, 2, 3],
    })
    out = restrict_lcia_metrics(df, lcia_methods=['EF v3.1'])
    assert list(out.Value) == [1, 2]
