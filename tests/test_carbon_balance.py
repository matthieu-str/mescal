import copy
import pandas as pd
import pytest
from mescal.esm import ESM
from mescal.database import Database

# One ESM technology: a passenger car running on diesel (fossil) and biodiesel (biogenic).
# LCI structure (after double-counting removal):
#   CAR_BIODIESEL_B20, Operation (no direct emissions, receives the correction flows)
#     -> market for transport, passenger car, diesel (no direct emissions, not in the double-counting list)
#          -> 0.7 transport, passenger car, diesel, EURO 6 (direct emissions)
#          -> 0.3 transport, passenger car, diesel, EURO 4 (direct emissions)

CO2_F, CO2_B = 'Carbon dioxide, fossil', 'Carbon dioxide, non-fossil'
CO_F, CO_B = 'Carbon monoxide, fossil', 'Carbon monoxide, non-fossil'
CH4_F, CH4_B = 'Methane, fossil', 'Methane, non-fossil'
C_PER_KG = {CO2_F: 12 / 44, CO2_B: 12 / 44, CO_F: 12 / 28, CO_B: 12 / 28, CH4_F: 12 / 16, CH4_B: 12 / 16}  # kg C / kg
FOSSIL_FLOWS, BIOGENIC_FLOWS = [CO2_F, CO_F, CH4_F], [CO2_B, CO_B, CH4_B]


def biosphere_exc(name, amount, code):
    return {'name': name, 'categories': ('air', 'non-urban air or from high stacks'), 'amount': amount,
            'type': 'biosphere', 'code': code, 'unit': 'kilogram', 'database': 'biosphere3'}


def activity(name, code, exchanges):
    return {
        'name': name, 'reference product': 'transport, passenger car', 'unit': 'kilometer', 'location': 'CH',
        'database': 'esm_db', 'code': code,
        'exchanges': [{'name': name, 'product': 'transport, passenger car', 'location': 'CH', 'amount': 1,
                       'type': 'production', 'code': code, 'unit': 'kilometer', 'database': 'esm_db'}] + exchanges,
    }


def technosphere_exc(name, amount, code, unit='kilometer', database='esm_db'):
    # Links between foreground layers point to the ESM database (relinked during the double-counting removal), other
    # exchanges (background inputs, waste flows) point to the main database
    return {'name': name, 'product': name, 'location': 'CH', 'amount': amount, 'type': 'technosphere',
            'code': code, 'unit': unit, 'database': database}


dummy_db = [
    activity('CAR_BIODIESEL_B20, Operation', 'CAR_OP', [
        technosphere_exc('market for transport, passenger car, diesel', 1, 'MARKET'),
    ]),
    activity('market for transport, passenger car, diesel', 'MARKET', [
        technosphere_exc('transport, passenger car, diesel, EURO 6', 0.7, 'CAR_A'),
        technosphere_exc('transport, passenger car, diesel, EURO 4', 0.3, 'CAR_B'),
    ]),
    activity('transport, passenger car, diesel, EURO 6', 'CAR_A', [
        technosphere_exc('market for diesel', 0, 'DIESEL', 'kilogram'),  # removed during double-counting correction
        biosphere_exc(CO2_F, 0.17, 'B1'),
        biosphere_exc(CO2_B, 0.02, 'B2'),
        biosphere_exc(CO_F, 0.001, 'B3'),
        biosphere_exc(CH4_F, 0.0001, 'B4'),
        {'name': 'Occupation, unspecified', 'categories': ('natural resource', 'land'), 'amount': 10,
         'type': 'biosphere', 'code': 'B5', 'unit': 'square meter-year', 'database': 'biosphere3'},
    ]),
    activity('transport, passenger car, diesel, EURO 4', 'CAR_B', [
        technosphere_exc('market for diesel', 0, 'DIESEL', 'kilogram'),  # removed during double-counting correction
        biosphere_exc(CO2_F, 0.20, 'B1'),
        biosphere_exc(CO2_B, 0.03, 'B2'),
        biosphere_exc(CO_F, 0.002, 'B3'),
        biosphere_exc(CH4_F, 0.0002, 'B4'),
    ]),
]
LAYERS = {'CAR_OP': 1.0, 'CAR_A': 0.7, 'CAR_B': 0.3}  # cumulated amounts per km of the first layer

biosphere_db = [{'name': name, 'categories': ('air',), 'code': name, 'database': 'biosphere3'} for name in C_PER_KG]

activities_subject_to_double_counting = pd.DataFrame([
    ['CAR_BIODIESEL_B20', 'CAR_A', 0.7, 'Operation'],
    ['CAR_BIODIESEL_B20', 'CAR_B', 0.3, 'Operation'],
], columns=['Name', 'Activity code', 'Amount', 'Type'])  # the first layer (CAR_OP) is missing on purpose

mapping = pd.DataFrame([
    ['CAR_BIODIESEL_B20', 'Operation', 'transport, passenger car', 'transport, passenger car, diesel, EURO 6', 'CH',
     'CAR_OP'],
], columns=['Name', 'Type', 'Product', 'Activity', 'Location', 'New_code'])

KM_PER_PKM = 0.667
unit_conversion = pd.DataFrame([
    ['CAR_BIODIESEL_B20', 'Operation', KM_PER_PKM, 'kilometer', 'person kilometer'],
], columns=['Name', 'Type', 'Value', 'LCA', 'ESM'])

C_FUEL = 0.07272  # kg C / kWh, same value for diesel and biodiesel
carbon_content = pd.DataFrame([
    [CO2_F, 12 / 44, 'Fossil'],
    ['Carbon dioxide, biogenic', 12 / 44, 'Biogenic'],
    [CO_F, 12 / 28, 'Fossil'],
    ['Carbon monoxide, biogenic', 12 / 28, 'Biogenic'],
    [CH4_F, 12 / 16, 'Fossil'],
    ['Methane, biogenic', 12 / 16, 'Biogenic'],
    ['DIESEL', C_FUEL, 'Fossil'],
    ['BIO_DIESEL', C_FUEL, 'Biogenic'],
    ['CO2_C', 12 / 44, 'Both'],
    ['CO2_S', 12 / 44, 'Both'],
    ['ELECTRICITY_LV', 0, None],
], columns=['Flow', 'carbon_content', 'Type'])

DIESEL, BIO_DIESEL = 0.4, 0.1  # kWh / pkm
base_model = [
    ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
    ['CAR_BIODIESEL_B20', 'DIESEL', -DIESEL],
    ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -BIO_DIESEL],
    ['CAR_BIODIESEL_B20', 'CO2_E', 0.12],  # not in carbon_content: ignored
]


def make_esm(model_rows, tech_specifics=None, lci_db=None, carbon_content_df=None):
    db = copy.deepcopy(lci_db if lci_db is not None else dummy_db)
    esm = ESM(
        mapping=mapping,
        model=pd.DataFrame(model_rows, columns=['Name', 'Flow', 'Amount']),
        unit_conversion=unit_conversion,
        mapping_esm_flows_to_CPC_cat=pd.DataFrame(columns=['Flow', 'CPC']),
        esm_db_name='esm_db',
        main_database=Database(db_as_list=db),
        tech_specifics=tech_specifics,
        carbon_content=carbon_content if carbon_content_df is None else carbon_content_df,
    )
    esm.biosphere_db = Database(db_as_list=copy.deepcopy(biosphere_db))
    esm.df_activities_subject_to_double_counting = activities_subject_to_double_counting
    return esm, {a['code']: a for a in db}


def run_carbon_balance(model_rows, tech_specifics=None, lci_db=None, carbon_content_df=None):
    esm, db = make_esm(model_rows, tech_specifics, lci_db, carbon_content_df)
    report = esm._solve_carbon_balance(write_carbon_balance_report=False, return_carbon_balance_report=True)
    return db, report


def direct_carbon(db, flows):
    """Direct carbon emissions of the whole foreground (kg C / pkm), including correction flows."""
    return sum(
        exc['amount'] * C_PER_KG[exc['name']] * layer_amount * KM_PER_PKM
        for code, layer_amount in LAYERS.items()
        for exc in db[code]['exchanges'] if exc['type'] == 'biosphere' and exc['name'] in flows
    )


def correction_flows(db):
    return [(exc['name'], exc['amount']) for exc in db['CAR_OP']['exchanges']
            if exc.get('comment') == 'Correction flow added for carbon balance']


def comment(report, carbon_type):
    return report[report['Carbon type'] == carbon_type]['Comment'].iloc[0].strip()


def carbon_shares(db):
    """Shares of carbon emitted as CO and CH4 in the foreground, both carbon types together."""
    total = direct_carbon(db, FOSSIL_FLOWS + BIOGENIC_FLOWS)
    return direct_carbon(db, [CO_F, CO_B]) / total, direct_carbon(db, [CH4_F, CH4_B]) / total


R_CO, R_CH4 = carbon_shares({a['code']: a for a in dummy_db})  # speciation of the original dataset
C_DIESEL, C_BIO_DIESEL = DIESEL * C_FUEL, BIO_DIESEL * C_FUEL  # kg C / pkm


@pytest.mark.tags("workflow")
def test_carbon_balance_is_solved():
    db, report = run_carbon_balance(base_model)

    # Carbon in the direct emissions matches the carbon in the fuels, for both carbon types
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(C_BIO_DIESEL)

    # The CO2/CO/CH4 speciation of the original dataset is kept, for both carbon types
    assert direct_carbon(db, [CO_F]) == pytest.approx(C_DIESEL * R_CO)
    assert direct_carbon(db, [CH4_F]) == pytest.approx(C_DIESEL * R_CH4)
    assert direct_carbon(db, [CO_B]) == pytest.approx(C_BIO_DIESEL * R_CO)
    assert direct_carbon(db, [CH4_B]) == pytest.approx(C_BIO_DIESEL * R_CH4)

    # Corrections are added to the first layer only, one per species and carbon type
    assert sorted(name for name, _ in correction_flows(db)) == sorted(FOSSIL_FLOWS + BIOGENIC_FLOWS)
    assert len([e for e in db['CAR_A']['exchanges'] if e['type'] == 'biosphere']) == 5  # lower layers untouched

    assert set(report['Carbon type']) == {'Fossil', 'Biogenic', 'Both'}
    assert (report['Comment'] == '').all()


@pytest.mark.tags("workflow")
def test_carbon_balance_second_run_adds_nothing():
    # Correction flows of the first layer are accounted for: running the method twice changes nothing
    esm, db = make_esm(base_model)
    esm._solve_carbon_balance(write_carbon_balance_report=False)
    assert len(correction_flows(db)) == 6
    esm._solve_carbon_balance(write_carbon_balance_report=False)
    assert len(correction_flows(db)) == 6  # no new (micro-)correction flows


@pytest.mark.tags("workflow")
def test_carbon_balance_second_run_adds_nothing_with_capture():
    # With captured CO2, the speciation of corrected emissions differs from the original one: corrected (balanced)
    # groups must not be processed again
    esm, db = make_esm(base_model + [['CAR_BIODIESEL_B20', 'CO2_C', 0.09]])
    esm._solve_carbon_balance(write_carbon_balance_report=False)
    n_flows = len(correction_flows(db))
    esm._solve_carbon_balance(write_carbon_balance_report=False)
    assert len(correction_flows(db)) == n_flows


@pytest.mark.tags("workflow")
def test_carbon_balance_emissions_scaled_down():
    # Much less fuel in the ESM than in the dataset: all carbon emissions are scaled down, none becomes negative
    model = [
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'DIESEL', -0.0005],
    ]
    db, report = run_carbon_balance(model)

    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(0.0005 * C_FUEL)
    assert direct_carbon(db, [CH4_F]) == pytest.approx(0.0005 * C_FUEL * R_CH4)
    assert all(direct_carbon(db, [f]) >= 0 for f in FOSSIL_FLOWS)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(0, abs=1e-12)  # no biogenic input


@pytest.mark.tags("workflow")
def test_carbon_balance_capture_reduces_co2_only():
    captured = 0.09  # kg CO2 / pkm, split 80 % fossil / 20 % biogenic (pro rata of the carbon in the fuels)
    db, report = run_carbon_balance(base_model + [['CAR_BIODIESEL_B20', 'CO2_C', captured]])

    c_captured = captured * 12 / 44
    fossil_share = DIESEL / (DIESEL + BIO_DIESEL)
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL - fossil_share * c_captured)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(C_BIO_DIESEL - (1 - fossil_share) * c_captured)
    # CO and CH4 totals of the dataset are kept, and split between carbon types pro rata of the fuels
    orig = {a['code']: a for a in dummy_db}
    assert direct_carbon(db, [CH4_F, CH4_B]) == pytest.approx(direct_carbon(orig, [CH4_F, CH4_B]))
    assert direct_carbon(db, [CH4_F]) == pytest.approx(fossil_share * direct_carbon(orig, [CH4_F, CH4_B]))
    assert direct_carbon(db, [CO_B]) == pytest.approx((1 - fossil_share) * direct_carbon(orig, [CO_F, CO_B]))


def dataset_with_capture(capture_rate):
    """Dummy dataset where CO2 emissions are already reduced by capture (CO and CH4 unchanged)."""
    lci_db = copy.deepcopy(dummy_db)
    for act in [a for a in lci_db if a['code'] in ['CAR_A', 'CAR_B']]:
        for e in act['exchanges']:
            if e.get('name') in (CO2_F, CO2_B):
                e['amount'] *= 1 - capture_rate
    return lci_db


@pytest.mark.tags("workflow")
def test_carbon_balance_capture_with_or_without_ccs_dataset():
    # The ESM captures 90 % of the carbon (CO2_C). Whether the dataset already includes the capture or not, the
    # results must be the same: CO and CH4 unchanged, CO2 closing the balance
    c_captured = 0.9 * (C_DIESEL + C_BIO_DIESEL)
    model = base_model + [['CAR_BIODIESEL_B20', 'CO2_C', c_captured * 44 / 12]]
    results = []
    for capture_rate in [0, 0.9]:
        lci_db = dataset_with_capture(capture_rate)
        db, report = run_carbon_balance(model, lci_db=lci_db)
        orig = {a['code']: a for a in lci_db}
        assert direct_carbon(db, [CH4_F, CH4_B]) == pytest.approx(direct_carbon(orig, [CH4_F, CH4_B]))
        assert direct_carbon(db, FOSSIL_FLOWS + BIOGENIC_FLOWS) == pytest.approx(C_DIESEL + C_BIO_DIESEL - c_captured)
        results.append([direct_carbon(db, [f]) for f in FOSSIL_FLOWS + BIOGENIC_FLOWS])
    assert results[0] == pytest.approx(results[1])


@pytest.mark.tags("workflow")
def test_carbon_balance_capture_biofuel_on_fossil_dataset():
    # e.g., BIOGAS_SMR_CCS mapped to a natural gas dataset with CCS: CO and CH4 become non-fossil
    lci_db = dataset_with_capture(0.9)
    c_bio = DIESEL + BIO_DIESEL
    db, report = run_carbon_balance([
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -c_bio],
        ['CAR_BIODIESEL_B20', 'CO2_C', 0.9 * c_bio * C_FUEL * 44 / 12],
    ], lci_db=lci_db)

    orig = {a['code']: a for a in lci_db}
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(0, abs=1e-12)
    assert direct_carbon(db, [CH4_B]) == pytest.approx(direct_carbon(orig, [CH4_F, CH4_B]))
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(0.1 * c_bio * C_FUEL)


@pytest.mark.tags("workflow")
def test_carbon_balance_capture_exceeds_co2_emissions():
    # Almost all the carbon is captured: CO2 emissions are set to zero, CO and CH4 are reduced to close the balance
    captured = 0.1325  # kg CO2 / pkm
    db, report = run_carbon_balance(base_model + [['CAR_BIODIESEL_B20', 'CO2_C', captured]])

    c_captured_fossil = captured * 12 / 44 * DIESEL / (DIESEL + BIO_DIESEL)
    assert direct_carbon(db, [CO2_F]) == pytest.approx(0, abs=1e-12)
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL - c_captured_fossil)
    assert direct_carbon(db, [CO_F]) / direct_carbon(db, [CH4_F]) == pytest.approx(R_CO / R_CH4)
    assert 'CO2 emissions set to zero' in comment(report, 'Fossil')


@pytest.mark.tags("workflow")
def test_carbon_balance_positive_imbalance():
    # More carbon captured than carbon in the fuels: all carbon emissions are set to zero
    db, report = run_carbon_balance(base_model + [['CAR_BIODIESEL_B20', 'CO2_C', 0.5]])

    for f in FOSSIL_FLOWS + BIOGENIC_FLOWS:
        assert direct_carbon(db, [f]) == pytest.approx(0, abs=1e-12)
    assert comment(report, 'Fossil').startswith('More carbon in outputs than inputs')


@pytest.mark.tags("workflow")
def test_carbon_balance_biofuel_on_fossil_dataset():
    # Car running on biodiesel only, mapped to a (mostly) fossil diesel dataset: all fossil emissions are removed,
    # and biogenic emissions are added with the speciation of the dataset (CH4 and CO become non-fossil)
    model = [
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -(DIESEL + BIO_DIESEL)],
    ]
    db, report = run_carbon_balance(model)

    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(0, abs=1e-12)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(C_DIESEL + C_BIO_DIESEL)
    assert direct_carbon(db, [CH4_B]) == pytest.approx((C_DIESEL + C_BIO_DIESEL) * R_CH4)


@pytest.mark.tags("workflow")
def test_carbon_balance_biofuel_on_fossil_dataset_already_balanced():
    # Same case, but the biogenic emissions of the dataset already match the biodiesel input (balanced biogenic
    # group): the fossil emissions must still be removed, since the technology has a carbon input
    c_bio_emissions = (0.7 * 0.02 + 0.3 * 0.03) * KM_PER_PKM * 12 / 44  # kg C / pkm
    model = [
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -c_bio_emissions / C_FUEL],
    ]
    db, report = run_carbon_balance(model)

    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(0, abs=1e-12)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(c_bio_emissions)


def digestion_like_db():
    """Dataset with biogenic CO2 and CH4 emissions, and a biogenic CO2 uptake larger than the CO2 emissions."""
    lci_db = copy.deepcopy(dummy_db)
    for act in [a for a in lci_db if a['code'] in ['CAR_A', 'CAR_B']]:
        act['exchanges'] = [e for e in act['exchanges'] if e['type'] != 'biosphere'] + [
            biosphere_exc(CO2_B, 0.30, 'X1'),
            biosphere_exc(CH4_B, 0.02, 'X2'),
            {'name': 'Carbon dioxide, in air', 'categories': ('natural resource', 'in air'), 'amount': 0.40,
             'type': 'biosphere', 'code': 'X3', 'unit': 'kilogram', 'database': 'biosphere3'},
        ]
    return lci_db


def uptake_amounts(db):
    return [e['amount'] for code in LAYERS for e in db[code]['exchanges'] if e['name'] == 'Carbon dioxide, in air']


@pytest.mark.tags("workflow")
def test_carbon_balance_double_counted_uptakes_removed():
    # Biogenic input in the ESM (e.g., WET_BIOMASS for anaerobic digestion): the uptake of the dataset is double
    # counted with it and is set to zero. CO2 and CH4 are scaled by the same factor, to match the ESM input only.
    db, report = run_carbon_balance(
        [['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1], ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -0.5]], lci_db=digestion_like_db())

    assert uptake_amounts(db) == [0, 0]
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(0.5 * C_FUEL)
    co2_0, ch4_0 = 0.30 * KM_PER_PKM * C_PER_KG[CO2_B], 0.02 * KM_PER_PKM * C_PER_KG[CH4_B]  # original values
    assert direct_carbon(db, [CO2_B]) / co2_0 == pytest.approx(direct_carbon(db, [CH4_B]) / ch4_0)
    assert report['Removed carbon uptakes (kg C / ESM output unit)'].iloc[0] == pytest.approx(
        0.40 * KM_PER_PKM * 12 / 44)


@pytest.mark.tags("workflow")
def test_carbon_balance_uptakes_kept_without_biogenic_input():
    # No biogenic input in the ESM: the uptake is kept and counted as a carbon input. It must not be netted with the
    # CO2 emissions, otherwise CO2 is seen as absent and the whole correction goes to CH4.
    db, report = run_carbon_balance(
        [['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1], ['CAR_BIODIESEL_B20', 'DIESEL', -0.5]], lci_db=digestion_like_db())

    assert uptake_amounts(db) == [0.40, 0.40]
    c_uptake = 0.40 * KM_PER_PKM * 12 / 44
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(c_uptake)
    co2_0, ch4_0 = 0.30 * KM_PER_PKM * C_PER_KG[CO2_B], 0.02 * KM_PER_PKM * C_PER_KG[CH4_B]
    assert direct_carbon(db, [CO2_B]) / co2_0 == pytest.approx(direct_carbon(db, [CH4_B]) / ch4_0)


@pytest.mark.tags("workflow")
def test_carbon_balance_uptakes_removed_with_co2_input():
    # Captured CO2 (CO2_C) consumed in the ESM: the uptake of the dataset is double counted with it and is set to zero
    db, report = run_carbon_balance([
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'CO2_C', -0.1],
        ['CAR_BIODIESEL_B20', 'DIESEL', 0.3],
    ], lci_db=digestion_like_db())

    assert uptake_amounts(db) == [0, 0]
    assert direct_carbon(db, FOSSIL_FLOWS + BIOGENIC_FLOWS) == pytest.approx(0.1 * 12 / 44 - 0.3 * C_FUEL)


@pytest.mark.tags("workflow")
def test_carbon_balance_removed_uptake_reported_with_type_of_esm_input():
    # CO2_TO_DIESEL-like case: biogenic 'in air' uptake, no biogenic emission, CO2_C typed fossil (from its outputs),
    # and slightly more carbon in the fuels than in the CO2_C. The removed uptake is reported on the fossil row.
    lci_db = copy.deepcopy(dummy_db)
    lci_db[0]['exchanges'].append(
        {'name': 'Carbon dioxide, in air', 'categories': ('natural resource', 'in air'), 'amount': 0.5,
         'type': 'biosphere', 'code': 'Z', 'unit': 'kilogram', 'database': 'biosphere3'})  # first layer
    for act in [a for a in lci_db if a['code'] in ['CAR_A', 'CAR_B']]:
        act['exchanges'] = [e for e in act['exchanges'] if e['type'] != 'biosphere'] + [biosphere_exc(CO2_F, 0.05, 'Y')]
    db, report = run_carbon_balance([
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'CO2_C', -0.361],
        ['CAR_BIODIESEL_B20', 'DIESEL', 1.36],
    ], lci_db=lci_db)

    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(0, abs=1e-12)
    fossil = report[report['Carbon type'] == 'Fossil']
    assert fossil['Removed carbon uptakes (kg C / ESM output unit)'].iloc[0] == pytest.approx(
        0.5 * KM_PER_PKM * 12 / 44)
    assert fossil['Comment'].iloc[0].startswith('More carbon in outputs than inputs')
    assert set(report['Carbon type']) == {'Fossil', 'Both'}  # no misleading (empty) biogenic row


@pytest.mark.tags("workflow")
def test_carbon_balance_negative_emission_uptake_removed():
    # CO2-to-fuel dataset (e.g., CO2_TO_DIESEL) whose CO2 uptake is a negative 'Carbon dioxide, fossil' flow
    # (premise DAC datasets, or change_dac_biogenic_carbon_flow): it is an uptake, double counted with CO2_C
    lci_db = copy.deepcopy(dummy_db)
    for act in [a for a in lci_db if a['code'] in ['CAR_A', 'CAR_B']]:
        act['exchanges'] = [e for e in act['exchanges'] if e['type'] != 'biosphere'] + [
            biosphere_exc(CO2_F, -0.40, 'Y1'),
            biosphere_exc(CO2_F, 0.05, 'Y2'),
        ]
    db, report = run_carbon_balance([
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'CO2_C', -0.1],
        ['CAR_BIODIESEL_B20', 'DIESEL', 0.3],
    ], lci_db=lci_db)

    assert [e['amount'] for e in db['CAR_A']['exchanges'] if e['type'] == 'biosphere'] == [0, 0.05]
    assert direct_carbon(db, FOSSIL_FLOWS + BIOGENIC_FLOWS) == pytest.approx(0.1 * 12 / 44 - 0.3 * C_FUEL)
    assert report[report['Carbon type'] != 'Both']['Removed carbon uptakes (kg C / ESM output unit)'].sum() == pytest.approx(0.40 * KM_PER_PKM * 12 / 44)


@pytest.mark.tags("workflow")
def test_carbon_balance_single_activity_comment():
    esm, db = make_esm(base_model)
    esm._solve_carbon_balance(write_carbon_balance_report=False)
    esm._solve_carbon_balance(write_carbon_balance_report=False)
    assert db['CAR_OP']['comment'].count('have been added for carbon balance') == 1
    assert 'comment' not in db['CAR_A']  # lower layers untouched


@pytest.mark.tags("workflow")
def test_carbon_balance_report_total_includes_balanced_type():
    # Biogenic carbon already balanced: it is reported (without correction) and included in the total row ('Both')
    c_bio_emissions = (0.7 * 0.02 + 0.3 * 0.03) * KM_PER_PKM * 12 / 44  # kg C / pkm
    db, report = run_carbon_balance([
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'DIESEL', -DIESEL],
        ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -c_bio_emissions / C_FUEL],
    ])

    assert set(report['Carbon type']) == {'Fossil', 'Biogenic', 'Both'}
    assert comment(report, 'Biogenic') == 'Balanced: no correction.'
    both = report[report['Carbon type'] == 'Both'].iloc[0]
    assert both['Carbon in (kg C / ESM output unit)'] == pytest.approx(-(C_DIESEL + c_bio_emissions))
    assert both['Carbon out (emissions only) after correction (kg C / ESM output unit)'] == pytest.approx(
        direct_carbon(db, FOSSIL_FLOWS + BIOGENIC_FLOWS))


@pytest.mark.tags("workflow")
def test_carbon_balance_co2_flows_leak():
    # Captured CO2 is stored with a 5 % leak: the leak is emitted as CO2 only ('Both' flows: fossil by default)
    model = [
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'ELECTRICITY_LV', -0.2],
        ['CAR_BIODIESEL_B20', 'CO2_C', -0.1],
        ['CAR_BIODIESEL_B20', 'CO2_S', 0.095],
    ]
    db, report = run_carbon_balance(model)

    assert direct_carbon(db, [CO2_F]) == pytest.approx(0.005 * 12 / 44)
    assert direct_carbon(db, [CO_F, CH4_F]) == pytest.approx(0, abs=1e-12)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(0, abs=1e-12)


@pytest.mark.tags("workflow")
def test_carbon_balance_co2_flows_as_feedstock():
    # Captured CO2 converted into a fuel: the carbon that is not in the fuel is emitted as CO2 only
    model = [
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'CO2_C', -0.1],
        ['CAR_BIODIESEL_B20', 'DIESEL', 0.3],
    ]
    db, report = run_carbon_balance(model)

    assert direct_carbon(db, [CO2_F]) == pytest.approx(0.1 * 12 / 44 - 0.3 * C_FUEL)
    assert direct_carbon(db, [CO_F, CH4_F]) == pytest.approx(0, abs=1e-12)


@pytest.mark.tags("workflow")
def test_carbon_balance_no_carbon_input():
    # Electric car mapped to the same dataset: no carbon input, existing emissions are kept
    # The captured CO2 ('Both') has no carbon input to take its type from: fossil by default
    model = [
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'ELECTRICITY_LV', -0.2],
        ['CAR_BIODIESEL_B20', 'CO2_C', 0.01],
    ]
    db, report = run_carbon_balance(model)

    assert correction_flows(db) == []
    assert all(c.startswith('No carbon input detected') for c in report[report['Carbon type'] != 'Both']['Comment'])
    fossil = report[report['Carbon type'] == 'Fossil']
    assert fossil['CO2 out (as a product) (kg C / ESM output unit)'].iloc[0] == pytest.approx(0.01 * 12 / 44)


@pytest.mark.tags("workflow")
def test_carbon_balance_exception_list():
    tech_specifics = pd.DataFrame([['CAR_BIODIESEL_B20', 'No carbon balance', None]],
                                  columns=['Name', 'Specifics', 'Amount'])
    db, report = run_carbon_balance(base_model, tech_specifics=tech_specifics)

    assert correction_flows(db) == []
    assert all(c == 'Exception list (tech_specifics file).' for c in report[report['Carbon type'] != 'Both']['Comment'])


def additional_carbon_flow(amount):
    return pd.DataFrame([['CAR_BIODIESEL_B20', 'Carbon balance (add correction flow)', amount]], columns=['Name', 'Specifics', 'Amount'])


@pytest.mark.tags("workflow")
def test_carbon_balance_additional_carbon_output():
    # Carbon leaving the process in a carrier that is not in the LCI dataset (e.g., dust, wastewater): less carbon is
    # emitted. The additional output takes the carbon types of the inputs (80 % fossil, 20 % biogenic).
    c_out = 0.002  # kg C / pkm
    db, report = run_carbon_balance(base_model, tech_specifics=additional_carbon_flow(c_out))

    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL - 0.8 * c_out)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(C_BIO_DIESEL - 0.2 * c_out)


@pytest.mark.tags("workflow")
def test_carbon_balance_additional_carbon_input():
    # Carbon entering the process out of the scope of the ESM (e.g., process carbon): with no other carbon input, the
    # technology is now balanced instead of being skipped. The input has no reference on the other side: fossil.
    c_in = 0.01  # kg C / pkm
    db, report = run_carbon_balance([
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'ELECTRICITY_LV', -0.2],
    ], tech_specifics=additional_carbon_flow(-c_in))

    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(c_in)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(0, abs=1e-12)


@pytest.mark.tags("workflow")
def test_carbon_balance_input_checks():
    db = copy.deepcopy(dummy_db)
    esm = ESM(mapping=mapping, model=pd.DataFrame(base_model, columns=['Name', 'Flow', 'Amount']),
              unit_conversion=unit_conversion, mapping_esm_flows_to_CPC_cat=pd.DataFrame(columns=['Flow', 'CPC']),
              esm_db_name='esm_db', main_database=Database(db_as_list=db))
    esm.esm_db = Database(db_as_list=db)
    esm.biosphere_db = Database(db_as_list=copy.deepcopy(biosphere_db))
    esm.df_activities_subject_to_double_counting = activities_subject_to_double_counting

    esm.carbon_content = carbon_content[carbon_content.Flow != 'Methane, biogenic']
    with pytest.raises(ValueError, match='missing from your carbon_content'):
        esm._solve_carbon_balance(write_carbon_balance_report=False)

    no_type = carbon_content.copy()
    no_type.loc[no_type.Flow == 'DIESEL', 'Type'] = None
    esm.carbon_content = no_type
    with pytest.raises(ValueError, match='A carbon type must be added'):
        esm._solve_carbon_balance(write_carbon_balance_report=False)

# Waste flows of the LCI dataset (negative technosphere exchanges), e.g., digester sludge of an anaerobic digestion
C_SLUDGE, C_MSW = 0.0297, 0.302  # kg C / kg of waste
C_LIMESTONE, C_METHANOL = 0.12, 0.375  # kg C / kg
carbon_content_with_waste = pd.concat([
    carbon_content.assign(Unit='kg C/kWh', Direction='Both'),
    pd.DataFrame([
        ['digester sludge', C_SLUDGE, 'Biogenic', 'kg C/kilogram', 'Output'],
        ['municipal solid waste', C_MSW, 'Both', 'kg C/kilogram', None],  # empty direction: both sides
        ['inert waste', 0, None, 'kg C/kilogram', 'Output'],
        ['limestone', C_LIMESTONE, 'Fossil', 'kg C/kilogram', 'Input'],
        ['methanol', C_METHANOL, 'Fossil', 'kg C/kilogram', 'Both'],
    ], columns=['Flow', 'carbon_content', 'Type', 'Unit', 'Direction']),
], ignore_index=True)


def dataset_with_lci_flows(flows):
    """Dummy dataset with background technosphere exchanges in the EURO 6 car (second layer, 0.7 km per km):
    [(product, amount per km, unit)], with negative amounts for waste flows and positive amounts for inputs"""
    lci_db = copy.deepcopy(dummy_db)
    lci_db[2]['exchanges'] += [technosphere_exc(product, amount, f'W{i}', unit, database='ecoinvent')
                               for i, (product, amount, unit) in enumerate(flows)]
    return lci_db


def dataset_with_waste(wastes):
    """Same with waste outputs only, given with positive amounts"""
    return dataset_with_lci_flows([(product, -amount, unit) for product, amount, unit in wastes])


@pytest.mark.tags("workflow")
def test_carbon_balance_waste_flow():
    # Carbon leaving in a biogenic waste (digester sludge) is not emitted: biogenic emissions are reduced accordingly.
    # The waste is in the second layer and per km (LCA unit): its carbon must be converted to kg C / pkm.
    lci_db = dataset_with_waste([('digester sludge', 0.2, 'kilogram')])
    esm, db = make_esm(base_model, lci_db=lci_db, carbon_content_df=carbon_content_with_waste)
    report = esm._solve_carbon_balance(write_carbon_balance_report=False, return_carbon_balance_report=True)

    c_waste = 0.7 * 0.2 * C_SLUDGE * KM_PER_PKM  # kg C / pkm
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(C_BIO_DIESEL - c_waste)
    biogenic = report[report['Carbon type'] == 'Biogenic'].iloc[0]
    assert biogenic['Carbon out (waste flows only) (kg C / ESM output unit)'] == pytest.approx(c_waste)
    assert biogenic['Carbon out (products only) (kg C / ESM output unit)'] == pytest.approx(c_waste)
    assert biogenic['Net carbon (kg C / ESM output unit)'] == pytest.approx(  # before correction
        biogenic['Carbon out (emissions only) (kg C / ESM output unit)'] + c_waste - C_BIO_DIESEL)

    # Waste flows are not modified: a second run adds nothing
    n_flows = len(correction_flows(db))
    esm._solve_carbon_balance(write_carbon_balance_report=False)
    assert len(correction_flows(db)) == n_flows


@pytest.mark.tags("workflow")
def test_carbon_balance_waste_flow_both_types():
    # A mixed waste ('Both') takes the carbon types of the inputs (80 % fossil, 20 % biogenic). A waste without carbon
    # changes nothing.
    lci_db = dataset_with_waste([('municipal solid waste', 0.01, 'kilogram'), ('inert waste', 1, 'kilogram')])
    db, report = run_carbon_balance(base_model, lci_db=lci_db, carbon_content_df=carbon_content_with_waste)

    c_waste = 0.7 * 0.01 * C_MSW * KM_PER_PKM
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL - 0.8 * c_waste)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(C_BIO_DIESEL - 0.2 * c_waste)


@pytest.mark.tags("workflow")
def test_carbon_balance_waste_flow_missing_from_carbon_content():
    # A waste flow missing from the carbon_content file is ignored, with a warning. Other negative technosphere flows
    # (e.g., electricity as a by-product) are not reported as waste flows.
    lci_db = dataset_with_waste([('unknown waste', 0.1, 'kilogram'), ('electricity, low voltage', 0.1, 'kilowatt hour')])
    esm, db = make_esm(base_model, lci_db=lci_db, carbon_content_df=carbon_content_with_waste)
    warnings = []
    esm.logger.warning = warnings.append  # the mescal logger does not propagate to pytest
    esm._solve_carbon_balance(write_carbon_balance_report=False)

    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(C_BIO_DIESEL)
    waste_warning = [w for w in warnings if w.startswith('Waste flows')]
    assert len(waste_warning) == 1 and 'unknown waste' in waste_warning[0]
    assert 'electricity, low voltage' not in waste_warning[0]


@pytest.mark.tags("workflow")
def test_carbon_balance_waste_flow_unit_mismatch():
    lci_db = dataset_with_waste([('digester sludge', 0.2, 'cubic meter')])
    with pytest.raises(ValueError, match='does not match the unit'):
        run_carbon_balance(base_model, lci_db=lci_db, carbon_content_df=carbon_content_with_waste)


ELECTRIC_MODEL = [['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1], ['CAR_BIODIESEL_B20', 'ELECTRICITY_LV', -0.2]]


@pytest.mark.tags("workflow")
def test_carbon_balance_lci_input_with_esm_fuel():
    # Process carbon out of the ESM scope (e.g., limestone in a kiln) in a technology with an ESM fuel: its carbon is
    # an input of the balance, and its CO2 is kept on top of the fuel emissions
    lci_db = dataset_with_lci_flows([('limestone', 0.01, 'kilogram')])
    db, report = run_carbon_balance(base_model, lci_db=lci_db, carbon_content_df=carbon_content_with_waste)

    c_limestone = 0.7 * 0.01 * C_LIMESTONE * KM_PER_PKM  # kg C / pkm
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL + c_limestone)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(C_BIO_DIESEL)
    fossil = report[report['Carbon type'] == 'Fossil'].iloc[0]
    assert fossil['Carbon in (LCI technosphere inputs) (kg C / ESM output unit)'] == pytest.approx(-c_limestone)
    assert fossil['Carbon in (excl. LCI technosphere inputs) (kg C / ESM output unit)'] == pytest.approx(-C_DIESEL)


@pytest.mark.tags("workflow")
def test_carbon_balance_lci_input_keeps_safeguard():
    # No carbon input in the ESM: an LCI input (here, limestone) does not lift the safeguard, the existing emissions
    # (which may come from carbon sources not covered by the carbon_content file) are kept
    lci_db = dataset_with_lci_flows([('limestone', 0.01, 'kilogram')])
    db, report = run_carbon_balance(ELECTRIC_MODEL, lci_db=lci_db, carbon_content_df=carbon_content_with_waste)

    assert correction_flows(db) == []
    assert comment(report, 'Fossil').startswith('No carbon input detected')


@pytest.mark.tags("workflow")
def test_carbon_balance_layer_link_not_counted():
    # The link from the first layer to the next foreground layer (relinked to the ESM database) is not an input, even
    # if its product is in the carbon_content file: the next layer is scanned itself
    lci_db = copy.deepcopy(dummy_db)
    lci_db[0]['exchanges'][1].update(product='methanol', unit='kilogram')  # CAR_OP -> MARKET, database 'esm_db'
    db, report = run_carbon_balance(base_model, lci_db=lci_db, carbon_content_df=carbon_content_with_waste)

    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL)
    assert (report['Carbon in (LCI technosphere inputs) (kg C / ESM output unit)'] == 0).all()


@pytest.mark.tags("workflow")
def test_carbon_balance_lci_input_missing_from_carbon_content():
    # An input missing from the carbon_content file is ignored, with a warning. Links between foreground layers are not
    # reported, even in kilograms.
    lci_db = dataset_with_lci_flows([('unknown input', 0.1, 'kilogram')])
    lci_db[0]['exchanges'][1].update(product='sulfate pulp', unit='kilogram')  # layer link
    esm, db = make_esm(base_model, lci_db=lci_db, carbon_content_df=carbon_content_with_waste)
    warnings = []
    esm.logger.warning = warnings.append
    esm._solve_carbon_balance(write_carbon_balance_report=False)

    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL)
    input_warning = [w for w in warnings if w.startswith('Input flows')]
    assert len(input_warning) == 1 and 'unknown input' in input_warning[0]
    assert 'sulfate pulp' not in input_warning[0]


@pytest.mark.tags("workflow")
def test_carbon_balance_direction():
    # 'Output' flow (digester sludge) used as an input, e.g., by an incinerator whose ESM input (WASTE) already carries
    # its carbon, and 'Input' flow (limestone) as a negative exchange: both are ignored, without warning. A flow with an
    # empty direction (municipal solid waste) is counted on both sides.
    lci_db = dataset_with_lci_flows([('digester sludge', 0.2, 'kilogram'), ('limestone', -0.01, 'kilogram'),
                                     ('municipal solid waste', 0.01, 'kilogram')])
    esm, db = make_esm(base_model, lci_db=lci_db, carbon_content_df=carbon_content_with_waste)
    warnings = []
    esm.logger.warning = warnings.append
    report = esm._solve_carbon_balance(write_carbon_balance_report=False, return_carbon_balance_report=True)

    c_msw = 0.7 * 0.01 * C_MSW * KM_PER_PKM  # input with no carbon output reference: fossil by default
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(C_DIESEL + c_msw)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(C_BIO_DIESEL)
    assert (report['Carbon out (waste flows only) (kg C / ESM output unit)'] == 0).all()
    assert not any(('digester sludge' in w) or ('limestone' in w) for w in warnings)


@pytest.mark.tags("workflow")
def test_carbon_balance_wrong_direction():
    wrong = carbon_content_with_waste.copy()
    wrong.loc[wrong.Flow == 'digester sludge', 'Direction'] = 'Out'
    with pytest.raises(ValueError, match='"Direction" column'):
        run_carbon_balance(base_model, carbon_content_df=wrong)


# ESM results database: the changes of the carbon balance in the ESM database are re-applied to the new datasets
RESULTS_DB = 'esm_db_results'
RESULTS_CODES = {'CAR_OP': 'CAR_OP', 'MARKET': 'R_MARKET', 'CAR_A': 'R_CAR_A', 'CAR_B': 'R_CAR_B'}


def results_db_from(lci_db):
    """Datasets as built by create_new_database_with_esm_results: new copies of the original (uncorrected) datasets.
    The first layer keeps its code (New_code) but gets a new name, the other layers get new codes but keep their names."""
    res = copy.deepcopy(lci_db)
    for act in res:
        act['database'] = RESULTS_DB
        if act['code'] == 'CAR_OP':
            act['name'] += ' (CAR_BIODIESEL_B20)'
        act['code'] = RESULTS_CODES[act['code']]
        for exc in act['exchanges']:
            if exc['type'] in ('production', 'technosphere') and exc['code'] in RESULTS_CODES:
                exc['code'], exc['database'] = RESULTS_CODES[exc['code']], RESULTS_DB
    return res


def without_exchange_comments(lci_db):
    """ESM database as loaded from Brightway: exchange comments are lost when extracted with wurst"""
    db = copy.deepcopy(list(lci_db))
    for act in db:
        for exc in act['exchanges']:
            exc.pop('comment', None)
    return db


def run_esm_results(model_rows, results_path, lci_db=None, results_db=None):
    """Carbon balance on the ESM database (report written in results_path), then re-applied to the ESM results database
    from the report. The ESM database is used without its exchange comments, as when it is loaded from Brightway."""
    lci_db = lci_db if lci_db is not None else dummy_db
    esm, db = make_esm(model_rows, lci_db=lci_db)
    esm.results_path_file = f'{results_path}/'
    esm._solve_carbon_balance()
    esm_db = Database(db_as_list=without_exchange_comments(db.values()))
    res = results_db if results_db is not None else results_db_from(lci_db)
    esm.main_database = Database(db_as_list=res + esm_db.db_as_list)
    esm.esm_db = esm_db
    warnings = []
    esm.logger.warning = warnings.append
    changes = esm._solve_carbon_balance(db_type='esm results', write_carbon_balance_report=False,
                                        return_carbon_balance_report=True)
    res_by_layer = {code: a for code in LAYERS for a in res if a['code'] == RESULTS_CODES[code]}
    return esm, esm_db, db, res_by_layer, changes, warnings


@pytest.mark.tags("workflow")
def test_carbon_balance_esm_results_db_same_emissions(tmp_path):
    # The new datasets get the same correction flows as the ESM database: same direct emissions, per carbon type and
    # species, although the first layer has another name
    esm, esm_db, db, res, changes, warnings = run_esm_results(base_model, tmp_path)

    for f in FOSSIL_FLOWS + BIOGENIC_FLOWS:
        assert direct_carbon(res, [f]) == pytest.approx(direct_carbon(db, [f]))
    assert sorted(n for n, _ in correction_flows(res)) == sorted(n for n, _ in correction_flows(db))
    assert res['CAR_OP']['name'] == 'CAR_BIODIESEL_B20, Operation (CAR_BIODIESEL_B20)'
    assert 'have been added for carbon balance' in res['CAR_OP']['comment']
    assert len([e for e in res['CAR_A']['exchanges'] if e['type'] == 'biosphere']) == 5  # lower layers untouched
    assert (changes.Change == 'Correction flow').sum() == 6


@pytest.mark.tags("workflow")
def test_carbon_balance_esm_results_db_removed_uptakes(tmp_path):
    # Uptakes set to zero in the lower layers of the ESM database (matched by name) are set to zero in the new datasets
    model = [['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1], ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -0.5]]
    esm, esm_db, db, res, changes, warnings = run_esm_results(model, tmp_path, lci_db=digestion_like_db())

    assert uptake_amounts(res) == [0, 0]
    assert direct_carbon(res, BIOGENIC_FLOWS) == pytest.approx(direct_carbon(db, BIOGENIC_FLOWS))
    assert (changes.Change == 'Removed carbon uptake').sum() == 2


@pytest.mark.tags("workflow")
def test_carbon_balance_esm_results_db_negative_emission_uptake(tmp_path):
    # Negative emission uptake (e.g., CO2_TO_DIESEL): only the negative exchange of the flow is set to zero
    lci_db = copy.deepcopy(dummy_db)
    for act in [a for a in lci_db if a['code'] in ['CAR_A', 'CAR_B']]:
        act['exchanges'] = [e for e in act['exchanges'] if e['type'] != 'biosphere'] + [
            biosphere_exc(CO2_F, -0.40, 'Y1'), biosphere_exc(CO2_F, 0.05, 'Y1')]
    model = [['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1], ['CAR_BIODIESEL_B20', 'CO2_C', -0.1],
             ['CAR_BIODIESEL_B20', 'DIESEL', 0.3]]
    esm, esm_db, db, res, changes, warnings = run_esm_results(model, tmp_path, lci_db=lci_db)

    assert [e['amount'] for e in res['CAR_A']['exchanges'] if e['type'] == 'biosphere'] == [0, 0.05]
    assert direct_carbon(res, FOSSIL_FLOWS + BIOGENIC_FLOWS) == pytest.approx(
        direct_carbon(db, FOSSIL_FLOWS + BIOGENIC_FLOWS))


@pytest.mark.tags("workflow")
def test_carbon_balance_esm_results_db_second_run_adds_nothing(tmp_path):
    esm, esm_db, db, res, changes, warnings = run_esm_results(base_model, tmp_path)
    esm._solve_carbon_balance(db_type='esm results', write_carbon_balance_report=False)
    assert len(correction_flows(res)) == 6
    assert any('already in' in w for w in warnings)


@pytest.mark.tags("workflow")
def test_carbon_balance_esm_results_db_technology_without_production(tmp_path):
    # No dataset in the ESM results database (no production): nothing is done, without error
    esm, esm_db, db, res, changes, warnings = run_esm_results(base_model, tmp_path, results_db=[])
    assert len(changes) == 0
    assert not any('No carbon balance changes found' in w for w in warnings)


@pytest.mark.tags("workflow")
def test_carbon_balance_wrong_db_type():
    with pytest.raises(ValueError, match='db_type must be'):
        make_esm(base_model)[0]._solve_carbon_balance(db_type='esm result', write_carbon_balance_report=False)


@pytest.mark.tags("workflow")
def test_carbon_balance_esm_results_db_loads_esm_db(monkeypatch, tmp_path):
    # Without self.esm_db (e.g., ESM database created in a previous session), the ESM database is loaded by its name,
    # to find the foreground layers of technologies with removed uptakes
    model = [['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1], ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -0.5]]
    esm, db = make_esm(model, lci_db=digestion_like_db())
    esm.results_path_file = f'{tmp_path}/'
    esm._solve_carbon_balance()
    esm_db = Database(db_as_list=without_exchange_comments(db.values()))
    res = results_db_from(digestion_like_db())
    esm.main_database = Database(db_as_list=res)
    esm.esm_db = None
    loaded = []
    monkeypatch.setattr('mescal.carbon_balance.Database', lambda name: loaded.append(name) or esm_db)
    esm._solve_carbon_balance(db_type='esm results', write_carbon_balance_report=False)

    assert loaded == ['esm_db']
    res_by_layer = {code: a for code in LAYERS for a in res if a['code'] == RESULTS_CODES[code]}
    assert uptake_amounts(res_by_layer) == [0, 0]
    assert direct_carbon(res_by_layer, FOSSIL_FLOWS + BIOGENIC_FLOWS) == pytest.approx(
        direct_carbon(db, FOSSIL_FLOWS + BIOGENIC_FLOWS))


@pytest.mark.tags("workflow")
def test_carbon_balance_esm_results_db_without_removed_uptakes_does_not_load_esm_db(monkeypatch, tmp_path):
    # Correction flows only: the report is enough, the ESM database is not needed
    esm, db = make_esm(base_model)
    esm.results_path_file = f'{tmp_path}/'
    esm._solve_carbon_balance()
    res = results_db_from(dummy_db)
    esm.main_database = Database(db_as_list=res)
    esm.esm_db = None
    monkeypatch.setattr('mescal.carbon_balance.Database', lambda name: pytest.fail(f'{name} should not be loaded'))
    esm._solve_carbon_balance(db_type='esm results', write_carbon_balance_report=False)

    res_by_layer = {code: a for code in LAYERS for a in res if a['code'] == RESULTS_CODES[code]}
    assert direct_carbon(res_by_layer, FOSSIL_FLOWS + BIOGENIC_FLOWS) == pytest.approx(
        direct_carbon(db, FOSSIL_FLOWS + BIOGENIC_FLOWS))


@pytest.mark.tags("workflow")
def test_carbon_balance_esm_results_db_missing_report(tmp_path):
    esm, db = make_esm(base_model)
    esm.results_path_file = f'{tmp_path}/'
    esm.main_database = Database(db_as_list=results_db_from(dummy_db))
    with pytest.raises(FileNotFoundError, match='carbon balance report'):
        esm._solve_carbon_balance(db_type='esm results', write_carbon_balance_report=False)


@pytest.mark.tags("workflow")
def test_carbon_balance_esm_results_db_report_without_changes(tmp_path):
    # No correction flow and no removed uptake in the report (e.g., balanced technology): nothing is changed
    esm, db = make_esm([['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1], ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -0.5]],
                       lci_db=digestion_like_db())
    esm.results_path_file = f'{tmp_path}/'
    esm._solve_carbon_balance()
    report = pd.read_csv(f'{tmp_path}/carbon_balance.csv')
    report[[c for c in report.columns if 'correction flow' in c or 'Removed carbon uptakes' in c]] = 0.0
    report.to_csv(f'{tmp_path}/carbon_balance.csv', index=False)
    res = results_db_from(digestion_like_db())
    esm.main_database = Database(db_as_list=res)
    warnings = []
    esm.logger.warning = warnings.append
    changes = esm._solve_carbon_balance(db_type='esm results', write_carbon_balance_report=False,
                                        return_carbon_balance_report=True)

    assert len(changes) == 0
    assert res == results_db_from(digestion_like_db())
    assert any('No carbon balance changes found' in w for w in warnings)