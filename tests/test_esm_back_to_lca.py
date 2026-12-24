import copy
import pandas as pd
import pytest
from mescal.esm import ESM
from mescal.database import Database, Dataset
from mescal.utils import random_code
from mescal.carbon_balance import CORRECTION_FLOW_COMMENT, REMOVED_UPTAKE_COMMENT

dummy_db = [
    {
        "name": "heat pump production",
        "reference product": "heat pump",
        "location": "CH",
        "unit": "unit",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "00000",
        "classifications": [("CPC", "1234: Construction")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "heat pump production",
                "product": "heat pump",
                "location": "CH",
                "unit": "unit",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "00000",
            }
        ]
    },
    {
        "name": "double-stage heat pump production",
        "reference product": "double-stage heat pump",
        "location": "CH",
        "unit": "unit",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "11000",
        "classifications": [("CPC", "1234: Construction")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "double-stage heat pump production",
                "product": "heat pump",
                "location": "CH",
                "unit": "unit",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "00000",
            }
        ]
    },
    {
        "name": "market for heat production by heat pump",
        "reference product": "heat",
        "location": "CH",
        "unit": "megajoule",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "99999",
        "classifications": [("CPC", "3000: Heat")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "market for heat production by heat pump",
                "product": "heat",
                "location": "CH",
                "unit": "megajoule",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "99999",
            },
            {
                "name": "heat production by heat pump",
                "product": "heat",
                "unit": "megajoule",
                "amount": 1,
                "type": "technosphere",
                "location": "CH",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "33333",
            }
        ]
    },
    {
        "name": "heat production by heat pump",
        "reference product": "heat",
        "location": "CH",
        "unit": "megajoule",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "33333",
        "classifications": [("CPC", "3000: Heat")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "heat production by heat pump",
                "product": "heat",
                "location": "CH",
                "unit": "megajoule",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "33333",
            },
            {
                "name": "market for electricity, low voltage",
                "product": "electricity, low voltage",
                "unit": "kilowatt hour",
                "amount": 0.1,
                "type": "technosphere",
                "location": "CH",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "a44444",
            },
            {
                "name": "refrigerant R134a production",
                "product": "refrigerant R134a",
                "unit": "kilogram",
                "amount": 3e-6,
                "type": "technosphere",
                "location": "CH",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "55555",
            },
            {
                "name": "heat pump production",
                "product": "heat pump",
                "location": "CH",
                "unit": "unit",
                "amount": 1e-6,
                "type": "technosphere",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "00000",
            }
        ]
    },
    {
        "name": "heat production by double-stage heat pump",
        "reference product": "heat",
        "location": "CH",
        "unit": "megajoule",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "88888",
        "classifications": [("CPC", "3000: Heat")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "heat production by double-stage heat pump",
                "product": "heat",
                "location": "CH",
                "unit": "megajoule",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "88888",
            },
            {
                "name": "market for electricity, low voltage",
                "product": "electricity, low voltage",
                "unit": "kilowatt hour",
                "amount": 0.08,
                "type": "technosphere",
                "location": "CH",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "a44444",
            },
            {
                "name": "refrigerant R134a production",
                "product": "refrigerant R134a",
                "unit": "kilogram",
                "amount": 3e-6,
                "type": "technosphere",
                "location": "CH",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "55555",
            },
            {
                "name": "double-stage heat pump production",
                "product": "double-stage heat pump",
                "location": "CH",
                "unit": "unit",
                "amount": 1e-6,
                "type": "technosphere",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "11000",
            }
        ]
    },
    {
        "name": "market for electricity, low voltage",
        "reference product": "electricity, low voltage",
        "location": "CH",
        "unit": "kilowatt hour",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "a44444",
        "classifications": [("CPC", "1000: Electricity")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "market for electricity, low voltage",
                "product": "electricity, low voltage",
                "location": "CH",
                "unit": "kilowatt hour",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "a44444",
            }
        ]
    },
    {
        "name": "refrigerant R134a production",
        "reference product": "refrigerant R134a",
        "location": "CH",
        "unit": "cubic meter",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "55555",
        "classifications": [("CPC", "9999: Refrigerants")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "refrigerant R134a production",
                "product": "refrigerant R134a",
                "location": "CH",
                "unit": "cubic meter",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "55555",
            }
        ]
    },
    {
        "name": "market for heat",
        "reference product": "heat",
        "location": "CH",
        "unit": "megajoule",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "54321",
        "classifications": [("CPC", "2000: Heat")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "market for heat",
                "product": "heat",
                "location": "CH",
                "unit": "megajoule",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "54321",
            },
            {
                "name": "heat production by direct electric heater",
                "product": "heat",
                "unit": "megajoule",
                "amount": 0.5,
                "type": "technosphere",
                "location": "CH",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "00011",
            },
            {
                "name": "heat production, from oil boiler",
                "product": "heat",
                "unit": "megajoule",
                "amount": 0.25,
                "type": "technosphere",
                "location": "CH",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "00022",
            },
            {
                "name": "heat production, from natural gas boiler",
                "product": "heat",
                "unit": "megajoule",
                "amount": 0.25,
                "type": "technosphere",
                "location": "CH",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "00033",
            }
        ]
    },
    {
        "name": "heat production by direct electric heater",
        "reference product": "heat",
        "location": "CH",
        "unit": "megajoule",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "00011",
        "classifications": [("CPC", "3000: Heat")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "heat production by direct electric heater",
                "product": "heat",
                "location": "CH",
                "unit": "megajoule",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "00011",
            }
        ]
    },
    {
        "name": "heat production, from oil boiler",
        "reference product": "heat",
        "location": "CH",
        "unit": "megajoule",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "00022",
        "classifications": [("CPC", "3000: Heat")],
        "exchanges": [
            {
                "name": "heat production, from oil boiler",
                "product": "heat",
                "location": "CH",
                "unit": "megajoule",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "00022",
            }
        ]
    },
    {
        "name": "heat production, from natural gas boiler",
        "reference product": "heat",
        "location": "CH",
        "unit": "megajoule",
        "database": "ecoinvent-3.9.1-cutoff",
        "code": "00033",
        "classifications": [("CPC", "3000: Heat")],
        "comment": "dummy comment",
        "exchanges": [
            {
                "name": "heat production, from natural gas boiler",
                "product": "heat",
                "location": "CH",
                "unit": "megajoule",
                "amount": 1,
                "type": "production",
                "database": "ecoinvent-3.9.1-cutoff",
                "code": "00033",
            }
        ]
    }
]

mapping = [
    ['HEAT_PUMP', 'Operation', 'heat', 'market for heat production by heat pump', 'CH', '/megajoule',
     'ecoinvent-3.9.1-cutoff', '99999'],
    ['HEAT_PUMP', 'Construction', 'heat pump', 'heat pump production', 'CH', '/unit', 'ecoinvent-3.9.1-cutoff',
     '00000'],
    ['HEAT_PUMP_DOUBLE_STAGE', 'Construction', 'double-stage heat pump', 'double-stage heat pump production', 'CH',
     '/unit', 'ecoinvent-3.9.1-cutoff', '11000'],
    ['HEAT_PUMP_DOUBLE_STAGE', 'Operation', 'heat', 'heat production by double-stage heat pump', 'CH',
     '/megajoule', 'ecoinvent-3.9.1-cutoff', '88888'],
    ['HEAT', 'Flow', 'heat', 'market for heat', 'CH', '/megajoule', 'ecoinvent-3.9.1-cutoff', '54321'],
]

mapping_esm_flows_to_CPC = [
    ['ELECTRICITY', ['1000: Electricity']],
    ['HEAT', ['2000: Heat']],
    ['TRANSPORT', ['5000: Transport']],
    ['CONSTRUCTION', ['1234: Construction']],
    ['REFRIGERANTS', ['9999: Refrigerants']],
]

model = [
    ['HEAT_PUMP', 'HEAT', 1],
    ['HEAT_PUMP', 'ELECTRICITY', -0.25],
    ['HEAT_PUMP_DOUBLE_STAGE', 'HEAT', 1],
    ['HEAT_PUMP_DOUBLE_STAGE', 'ELECTRICITY', -0.20],
]

esm_results = [
    ['HEAT_PUMP', 10, 0.002],
    ['HEAT_PUMP_DOUBLE_STAGE', 25, 0.005],
]

unit_conversion = [
    ['HEAT_PUMP', 'Operation', 3.6, 'megajoule', 'kilowatt hour'],
    ['HEAT_PUMP', 'Construction', 1/5, 'unit', 'kilowatt'],
    ['HEAT_PUMP_DOUBLE_STAGE', 'Operation', 3.6, 'megajoule', 'kilowatt hour'],
    ['HEAT_PUMP_DOUBLE_STAGE', 'Construction', 1/10, 'unit', 'kilowatt'],
]

lifetime = [
    ['HEAT_PUMP', 15, 20],
    ['HEAT_PUMP_DOUBLE_STAGE', 15, 20],
]

removed_flows_list = [
    ['HEAT_PUMP', 'Operation', 'heat', 'heat production by heat pump', 'CH', 'esm_db_name', 'xxx', 1e-06, 'unit', 'heat pump',
     'heat pump production', 'CH', 'ecoinvent-3.9.1-cutoff', '00000'],
    ['HEAT_PUMP_DOUBLE_STAGE', 'Operation', 'heat', 'HEAT_PUMP_DOUBLE_STAGE, Operation', 'CH', 'esm_db_name', 'yyy', 1e-06, 'unit',
     'double-stage heat pump', 'double-stage heat pump production', 'CH', 'ecoinvent-3.9.1-cutoff', '11000'],
]

mapping = pd.DataFrame(data=mapping, columns=['Name', 'Type', 'Product', 'Activity',
                                              'Location', 'Unit', 'Database', 'Current_code'])

mapping['New_code'] = mapping.apply(lambda x: random_code(), axis=1)
mapping_esm_flows_to_CPC = pd.DataFrame(mapping_esm_flows_to_CPC, columns=['Flow', 'CPC'])
model = pd.DataFrame(model, columns=['Name', 'Flow', 'Amount'])
esm_results = pd.DataFrame(esm_results, columns=['Name', 'Production', 'Capacity'])
unit_conversion = pd.DataFrame(unit_conversion, columns=['Name', 'Type', 'Value', 'LCA', 'ESM'])
lifetime = pd.DataFrame(lifetime, columns=['Name', 'LCA', 'ESM'])
removed_flows_list = pd.DataFrame(removed_flows_list, columns=[
    'Name', 'Type', 'Product', 'Activity', 'Location', 'Database', 'Code', 'Amount', 'Unit', 'Removed flow product',
    'Removed flow activity', 'Removed flow location', 'Removed flow database', 'Removed flow code'
])


@pytest.mark.tags("workflow")
def test_create_new_database_with_esm_results():

    esm = ESM(
        mapping=mapping,
        model=model,
        unit_conversion=unit_conversion,
        mapping_esm_flows_to_CPC_cat=mapping_esm_flows_to_CPC,
        esm_db_name="esm_db",
        esm_location="CH",
        locations_ranking=["CH", "RER", "GLO"],
        accepted_locations=["CH"],
        main_database=Database(db_as_list=dummy_db),
    )

    esm.df_flows_set_to_zero = pd.DataFrame()  # not needed for this test
    esm.double_counting_removal_amount = pd.DataFrame()  # not needed for this test

    esm_with_res_db = esm.create_new_database_with_esm_results(
        esm_results=esm_results,
        return_database=True,
        write_database=False,
        harmonize_capacity_factor_with_esm=False,
        remove_background_construction_flows=True,
    )  # no efficiency or carbon_content: no efficiency nor carbon balance harmonization by default

    full_db = esm_with_res_db + esm.main_database
    new_db_dict_name = full_db.db_as_dict_name

    new_act = new_db_dict_name[
        "market for heat", "heat", "CH", 'esm_db_results'
    ]
    new_act_technosphere_flows = Dataset(new_act).get_technosphere_flows()

    # Test the entries of the new dataset
    assert len(new_act_technosphere_flows) == 2  # single and double-stage HPs flows
    assert (((new_act_technosphere_flows[0]['name'] == 'market for heat production by heat pump (HEAT_PUMP)')
            & (new_act_technosphere_flows[1]['name'] == "heat production by double-stage heat pump (HEAT_PUMP_DOUBLE_STAGE)"))
            | ((new_act_technosphere_flows[1]['name'] == 'market for heat production by heat pump (HEAT_PUMP)')
            & (new_act_technosphere_flows[0]['name'] == "heat production by double-stage heat pump (HEAT_PUMP_DOUBLE_STAGE)")))
    if new_act_technosphere_flows[0]['name'] == 'market for heat production by heat pump (HEAT_PUMP)':
        assert new_act_technosphere_flows[0]['amount'] == 10 / (10 + 25)
        assert new_act_technosphere_flows[1]['amount'] == 25 / (10 + 25)
    else:
        assert new_act_technosphere_flows[1]['amount'] == 10 / (10 + 25)
        assert new_act_technosphere_flows[0]['amount'] == 25 / (10 + 25)

    # Test that double-counting removal on the construction flows has been done
    hp_act = new_db_dict_name[
        "heat production by heat pump", "heat", "CH", 'esm_db_results'
    ]
    hp_act_technosphere_flows = Dataset(hp_act).get_technosphere_flows()
    i = 0
    for exc in hp_act_technosphere_flows:
        if exc['name'] == 'heat pump production':
            i += 1
            assert exc['amount'] == 0
    assert i == 1

    i = 0
    double_stage_hp_act = new_db_dict_name[
        "heat production by double-stage heat pump (HEAT_PUMP_DOUBLE_STAGE)", "heat", "CH", 'esm_db_results'
    ]
    double_stage_hp_act_technosphere_flows = Dataset(double_stage_hp_act).get_technosphere_flows()
    for exc in double_stage_hp_act_technosphere_flows:
        if exc['name'] == 'double-stage heat pump production':
            i += 1
            assert exc['amount'] == 0
    assert i == 1

@pytest.mark.tags("workflow")
def test_correct_esm_and_lca_capacity_factor_differences():

    esm = ESM(
        mapping=mapping,
        model=model,
        unit_conversion=unit_conversion,
        mapping_esm_flows_to_CPC_cat=mapping_esm_flows_to_CPC,
        esm_db_name="esm_db",
        esm_location="CH",
        locations_ranking=["CH", "RER", "GLO"],
        accepted_locations=["CH"],
        main_database=Database(db_as_list=dummy_db),
        lifetime= lifetime,
    )

    esm.df_flows_set_to_zero = removed_flows_list
    esm.double_counting_removal_amount = pd.DataFrame()  # not needed for this test

    esm_with_res_db = esm.create_new_database_with_esm_results(
        esm_results=esm_results,
        return_database=True,
        write_database=False,
        harmonize_efficiency_with_esm=False,
        harmonize_carbon_balance_with_esm=False,
        harmonize_capacity_factor_with_esm=True,
        remove_background_construction_flows=False,
        write_cp_report=False,
    )

    full_db = esm_with_res_db + esm.main_database
    new_db_dict_name = full_db.db_as_dict_name

    hp_act = new_db_dict_name[
        "heat production by heat pump", "heat", "CH", 'esm_db_results'
    ]
    hp_act_technosphere_flows = Dataset(hp_act).get_technosphere_flows()
    i = 0
    for exc in hp_act_technosphere_flows:
        if exc['name'] == 'heat pump production':
            i+=1
            assert exc['amount'] == 0.002 * (1/5) / (15 * 10)  # Adjusted for capacity factor difference
    assert i == 1

    double_stage_hp_act = new_db_dict_name[
        "heat production by double-stage heat pump (HEAT_PUMP_DOUBLE_STAGE)", "heat", "CH", 'esm_db_results'
    ]
    i = 0
    double_stage_hp_act_technosphere_flows = Dataset(double_stage_hp_act).get_technosphere_flows()
    for exc in double_stage_hp_act_technosphere_flows:
        if exc['name'] == 'double-stage heat pump production':
            i+=1
            assert exc['amount'] == 0.005 * (1/10) / (15 * 25)  # Adjusted for capacity factor difference
    assert i == 1

@pytest.mark.tags("workflow")
def test_create_new_database_with_esm_results_carbon_balance(tmp_path):
    # With a carbon_content file, the carbon balance is harmonized by default, as in create_esm_database: the changes
    # listed in the carbon balance report are re-applied to the new datasets, although their names differ. The ESM
    # database has no exchange comments, as when it is loaded from Brightway.
    lci_db = copy.deepcopy(dummy_db)
    in_air = {'name': 'Carbon dioxide, in air', 'categories': ('natural resource', 'in air'), 'amount': 0.1,
              'type': 'biosphere', 'unit': 'kilogram', 'database': 'biosphere3', 'code': 'in_air',
              'input': ('biosphere3', 'in_air')}
    [a for a in lci_db if a['code'] == '33333'][0]['exchanges'].append(in_air)  # heat production by heat pump

    new_code = mapping[(mapping.Name == 'HEAT_PUMP') & (mapping.Type == 'Operation')].New_code.iloc[0]
    esm_db = [  # ESM database after the carbon balance: first layer (code New_code) and a lower layer
        {'name': 'HEAT_PUMP, Operation', 'reference product': 'heat', 'location': 'CH', 'unit': 'megajoule',
         'database': 'esm_db', 'code': new_code, 'exchanges': []},
        {'name': 'heat production by heat pump', 'reference product': 'heat', 'location': 'CH', 'unit': 'megajoule',
         'database': 'esm_db', 'code': 'esm_33333', 'exchanges': [dict(in_air, amount=0)]},
    ]
    # Carbon balance report of the ESM database: only the 'Fossil' and 'Biogenic' rows are used ('Both' is their sum)
    removed, co2 = 'Removed carbon uptakes (kg C / ESM output unit)', 'CO2 correction flow (kg CO2 / LCA output unit)'
    co, ch4 = 'CO correction flow (kg CO / LCA output unit)', 'CH4 correction flow (kg CH4 / LCA output unit)'
    pd.DataFrame([
        ['HEAT_PUMP', 'Biogenic', 0.01, 0.0, 0.0, 0.0],
        ['HEAT_PUMP', 'Both', 0.01, 0.05, 0.0, 0.0],
        ['HEAT_PUMP', 'Fossil', 0.0, 0.05, 0.0, 0.0],
    ], columns=['Name', 'Carbon type', removed, co2, co, ch4]).to_csv(tmp_path / 'carbon_balance.csv', index=False)

    esm = ESM(
        mapping=mapping,
        model=model,
        unit_conversion=unit_conversion,
        mapping_esm_flows_to_CPC_cat=mapping_esm_flows_to_CPC,
        esm_db_name="esm_db",
        esm_location="CH",
        locations_ranking=["CH", "RER", "GLO"],
        accepted_locations=["CH"],
        main_database=Database(db_as_list=lci_db),
        carbon_content=pd.DataFrame(columns=['Flow', 'carbon_content', 'Type']),
        results_path_file=f'{tmp_path}/',
    )
    esm.esm_db = Database(db_as_list=esm_db)
    esm.biosphere_db = Database(db_as_list=[
        {'name': 'Carbon dioxide, fossil', 'categories': ('air',), 'code': 'co2', 'database': 'biosphere3'}])
    esm.df_activities_subject_to_double_counting = pd.DataFrame(
        [['HEAT_PUMP', 'esm_33333', 1.0, 'Operation']], columns=['Name', 'Activity code', 'Amount', 'Type'])
    esm.df_flows_set_to_zero = pd.DataFrame()  # not needed for this test
    esm.double_counting_removal_amount = pd.DataFrame()  # not needed for this test

    esm_with_res_db = esm.create_new_database_with_esm_results(
        esm_results=esm_results,
        return_database=True,
        write_database=False,
        harmonize_capacity_factor_with_esm=False,
        remove_background_construction_flows=True,
    )
    res_dict = esm_with_res_db.db_as_dict_name

    first_layer = res_dict['market for heat production by heat pump (HEAT_PUMP)', 'heat', 'CH', 'esm_db_results']
    assert first_layer['code'] == new_code
    corrections = [e for e in first_layer['exchanges'] if e.get('comment') == CORRECTION_FLOW_COMMENT]
    assert [(e['name'], e['amount'], e['input']) for e in corrections] == [
        ('Carbon dioxide, fossil', 0.05, ('biosphere3', 'co2'))]
    lower_layer = res_dict['heat production by heat pump', 'heat', 'CH', 'esm_db_results']
    uptakes = [e for e in lower_layer['exchanges'] if e['name'] == 'Carbon dioxide, in air']
    assert [e['amount'] for e in uptakes] == [0]
    assert uptakes[0]['comment'].startswith(REMOVED_UPTAKE_COMMENT)
    assert in_air['amount'] == 0.1  # the original database is not modified