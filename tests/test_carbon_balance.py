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
CO_F, CH4_F = 'Carbon monoxide, fossil', 'Methane, fossil'
C_PER_KG = {CO2_F: 12 / 44, CO2_B: 12 / 44, CO_F: 12 / 28, CH4_F: 12 / 16}  # kg C / kg of species
FOSSIL_FLOWS, BIOGENIC_FLOWS = [CO2_F, CO_F, CH4_F], [CO2_B]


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


def technosphere_exc(name, amount, code, unit='kilometer'):
    return {'name': name, 'product': name, 'location': 'CH', 'amount': amount, 'type': 'technosphere',
            'code': code, 'unit': unit, 'database': 'esm_db'}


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

biosphere_db = [
    {'name': CO2_F, 'categories': ('air',), 'code': 'CO2F', 'database': 'biosphere3'},
    {'name': CO2_B, 'categories': ('air',), 'code': 'CO2B', 'database': 'biosphere3'},
]

activities_subject_to_double_counting = pd.DataFrame([
    ['CAR_BIODIESEL_B20', 'CAR_A', 0.7],
    ['CAR_BIODIESEL_B20', 'CAR_B', 0.3],
], columns=['Name', 'Activity code', 'Amount'])  # the first layer (CAR_OP) is missing on purpose

mapping = pd.DataFrame([
    ['CAR_BIODIESEL_B20', 'Operation', 'transport, passenger car', 'transport, passenger car, diesel, EURO 6', 'CH',
     'esm_db'],
], columns=['Name', 'Type', 'Product', 'Activity', 'Location', 'Database'])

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
    ['ELECTRICITY_LV', 0, None],
], columns=['Flow', 'carbon_content', 'Type'])

DIESEL, BIO_DIESEL = 0.4, 0.1  # kWh / pkm
base_model = [
    ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
    ['CAR_BIODIESEL_B20', 'DIESEL', -DIESEL],
    ['CAR_BIODIESEL_B20', 'BIO_DIESEL', -BIO_DIESEL],
    ['CAR_BIODIESEL_B20', 'CO2_E', 0.12],  # not in carbon_content: ignored
]


def make_esm(model_rows, tech_specifics=None):
    db = copy.deepcopy(dummy_db)
    esm = ESM(
        mapping=mapping,
        model=pd.DataFrame(model_rows, columns=['Name', 'Flow', 'Amount']),
        unit_conversion=unit_conversion,
        mapping_esm_flows_to_CPC_cat=pd.DataFrame(columns=['Flow', 'CPC']),
        esm_db_name='esm_db',
        main_database=Database(db_as_list=db),
        tech_specifics=tech_specifics,
    )
    esm.esm_db = Database(db_as_list=db)
    esm.biosphere_db = Database(db_as_list=copy.deepcopy(biosphere_db))
    esm.carbon_content = carbon_content
    esm.df_activities_subject_to_double_counting = activities_subject_to_double_counting
    return esm, {a['code']: a for a in db}


def run_carbon_balance(model_rows, tech_specifics=None):
    esm, db = make_esm(model_rows, tech_specifics)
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
    return {exc['name']: exc['amount'] for exc in db['CAR_OP']['exchanges']
            if exc.get('comment') == 'Correction flow added for carbon balance'}


def n_correction_flows(db):
    return len([exc for exc in db['CAR_OP']['exchanges']
                if exc.get('comment') == 'Correction flow added for carbon balance'])


def comment(report, carbon_type):
    return report[report['Carbon type'] == carbon_type]['Comment'].iloc[0].strip()


@pytest.mark.tags("workflow")
def test_carbon_balance_is_solved():
    db, report = run_carbon_balance(base_model)

    # Carbon in the direct emissions now matches the carbon in the fuels, for both carbon types
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(DIESEL * C_FUEL)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(BIO_DIESEL * C_FUEL)

    # Corrections are added to the first layer only: a negative fossil flow and a positive biogenic flow
    corrections = correction_flows(db)
    assert set(corrections) == {CO2_F, CO2_B}
    assert corrections[CO2_F] < 0 < corrections[CO2_B]
    assert len([e for e in db['CAR_A']['exchanges'] if e['type'] == 'biosphere']) == 5  # lower layers untouched

    assert set(report['Carbon type']) == {'Fossil', 'Biogenic'}
    assert (report['Comment'].str.strip() == '').all()


@pytest.mark.tags("workflow")
def test_carbon_balance_second_run_adds_nothing():
    # Correction flows of the first layer are accounted for: running the method twice changes nothing
    esm, db = make_esm(base_model)
    esm._solve_carbon_balance(write_carbon_balance_report=False)
    assert n_correction_flows(db) == 2
    esm._solve_carbon_balance(write_carbon_balance_report=False)
    assert n_correction_flows(db) == 2  # no new (micro-)correction flows


@pytest.mark.tags("workflow")
def test_carbon_balance_both_flow_is_split_pro_rata():
    captured = 0.09  # kg CO2 / pkm, split 80 % fossil / 20 % biogenic (pro rata of the carbon in the fuels)
    db, report = run_carbon_balance(base_model + [['CAR_BIODIESEL_B20', 'CO2_C', captured]])

    c_captured = captured * 12 / 44
    fossil_share = DIESEL / (DIESEL + BIO_DIESEL)
    assert direct_carbon(db, FOSSIL_FLOWS) == pytest.approx(DIESEL * C_FUEL - fossil_share * c_captured)
    assert direct_carbon(db, BIOGENIC_FLOWS) == pytest.approx(BIO_DIESEL * C_FUEL - (1 - fossil_share) * c_captured)


@pytest.mark.tags("workflow")
def test_carbon_balance_positive_imbalance():
    # More carbon captured than carbon in the fuels: CO2 emissions are set to zero, CO and CH4 are kept
    db, report = run_carbon_balance(base_model + [['CAR_BIODIESEL_B20', 'CO2_C', 0.5]])

    assert direct_carbon(db, [CO2_F]) == pytest.approx(0, abs=1e-12)
    assert direct_carbon(db, [CO2_B]) == pytest.approx(0, abs=1e-12)
    assert direct_carbon(db, [CO_F, CH4_F]) > 0
    assert comment(report, 'Fossil').startswith('More carbon in outputs than inputs')


@pytest.mark.tags("workflow")
def test_carbon_balance_correction_limited_to_existing_co2():
    # Almost no fossil fuel: removing all the excess carbon would make CO2 emissions negative
    model = [
        ['CAR_BIODIESEL_B20', 'MOB_PRIVATE', 1],
        ['CAR_BIODIESEL_B20', 'DIESEL', -0.0005],
    ]
    db, report = run_carbon_balance(model)

    assert direct_carbon(db, [CO2_F]) == pytest.approx(0, abs=1e-12)
    assert direct_carbon(db, [CO_F, CH4_F]) > 0
    assert 'CO2 correction factor limited to existing CO2 emissions' in comment(report, 'Fossil')
    # No biogenic input: biogenic emissions are kept
    assert CO2_B not in correction_flows(db)
    assert comment(report, 'Biogenic').startswith('No carbon input detected')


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

    assert correction_flows(db) == {}
    assert all(c.startswith('No carbon input detected') for c in report['Comment'].str.strip())
    fossil = report[report['Carbon type'] == 'Fossil']
    assert fossil['Carbon out (products only) (kg C / ESM output unit)'].iloc[0] == pytest.approx(0.01 * 12 / 44)


@pytest.mark.tags("workflow")
def test_carbon_balance_exception_list():
    tech_specifics = pd.DataFrame([['CAR_BIODIESEL_B20', 'No carbon balance', None]],
                                  columns=['Name', 'Specifics', 'Amount'])
    db, report = run_carbon_balance(base_model, tech_specifics=tech_specifics)

    assert correction_flows(db) == {}
    assert all(c == 'Exception list (tech_specifics file).' for c in report['Comment'].str.strip())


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