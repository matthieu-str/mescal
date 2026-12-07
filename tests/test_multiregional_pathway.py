import pandas as pd
import bw2data as bd
import pytest
from mescal.esm import MultiRegionalPathwayESM
from mescal.database import Database
from mescal.filesystem_constants import BW_PROJECT_NAME

mapping = [
    ['TRAIN_FREIGHT_DIESEL_LOC', 'Construction', 'locomotive', 'locomotive production'],
    ['TRAIN_FREIGHT_DIESEL_WAG', 'Construction', 'goods wagon', 'goods wagon production'],
    ['TRAIN_FREIGHT_DIESEL_LOC', 'Decommission', 'used locomotive', 'treatment of used locomotive'],
    ['TRAIN_FREIGHT_DIESEL_WAG', 'Decommission', 'used train, passenger, regional', 'treatment of used train, passenger, regional'],
    ['TRAIN_FREIGHT_DIESEL', 'Operation', 'transport, freight train', 'transport, freight train, diesel'],
    ['TRAIN_FREIGHT_BIODIESEL_LOC', 'Construction', 'locomotive', 'locomotive production'],
    ['TRAIN_FREIGHT_BIODIESEL_WAG', 'Construction', 'goods wagon', 'goods wagon production'],
    ['TRAIN_FREIGHT_BIODIESEL_LOC', 'Decommission', 'used locomotive', 'treatment of used locomotive'],
    ['TRAIN_FREIGHT_BIODIESEL_WAG', 'Decommission', 'used train, passenger, regional', 'treatment of used train, passenger, regional'],
    ['TRAIN_FREIGHT_BIODIESEL', 'Operation', 'transport, freight train', 'transport, freight train, diesel'],
    ['DIESEL', 'Resource', 'diesel', 'market for diesel'],
    ['MOB_FREIGHT_TRAIN', 'Flow', 'transport, freight train', 'market for transport, freight train'],
]

technology_compositions = [
    ['TRAIN_FREIGHT_DIESEL', 'Construction', "['TRAIN_FREIGHT_DIESEL_LOC', 'TRAIN_FREIGHT_DIESEL_WAG']"],
    ['TRAIN_FREIGHT_DIESEL', 'Decommission', "['TRAIN_FREIGHT_DIESEL_LOC', 'TRAIN_FREIGHT_DIESEL_WAG']"],
    ['TRAIN_FREIGHT_BIODIESEL', 'Construction', "['TRAIN_FREIGHT_BIODIESEL_LOC', 'TRAIN_FREIGHT_BIODIESEL_WAG']"],
    ['TRAIN_FREIGHT_BIODIESEL', 'Decommission', "['TRAIN_FREIGHT_BIODIESEL_LOC', 'TRAIN_FREIGHT_BIODIESEL_WAG']"],
]

unit_conversion = [
    ['TRAIN_FREIGHT_DIESEL_LOC', 'Construction', 2, 'unit', 'unit'],
    ['TRAIN_FREIGHT_DIESEL_WAG', 'Construction', 20, 'unit', 'unit'],
    ['TRAIN_FREIGHT_DIESEL', 'Construction', 2.5e-5, 'unit', 'ton kilometer per hour'],
    ['TRAIN_FREIGHT_DIESEL_LOC', 'Decommission', -1.5, 'unit', 'unit'],
    ['TRAIN_FREIGHT_DIESEL_WAG', 'Decommission', -1, 'unit', 'unit'],
    ['TRAIN_FREIGHT_DIESEL', 'Decommission', 3.5e-5, 'unit', 'ton kilometer per hour'],
    ['TRAIN_FREIGHT_DIESEL', 'Operation', 1, 'ton kilometer', 'ton kilometer'],
    ['TRAIN_FREIGHT_BIODIESEL_LOC', 'Construction', 2, 'unit', 'unit'],
    ['TRAIN_FREIGHT_BIODIESEL_WAG', 'Construction', 20, 'unit', 'unit'],
    ['TRAIN_FREIGHT_BIODIESEL', 'Construction', 2.5e-5, 'unit', 'ton kilometer per hour'],
    ['TRAIN_FREIGHT_BIODIESEL_LOC', 'Decommission', -1.5, 'unit', 'unit'],
    ['TRAIN_FREIGHT_BIODIESEL_WAG', 'Decommission', -1, 'unit', 'unit'],
    ['TRAIN_FREIGHT_BIODIESEL', 'Decommission', 3.5e-5, 'unit', 'ton kilometer per hour'],
    ['TRAIN_FREIGHT_BIODIESEL', 'Operation', 1, 'ton kilometer', 'ton kilometer'],
    ['DIESEL', 'Resource', 1/11.83, 'kilogram', 'kilowatt hour'],
    ['DIESEL', 'Flow', 1/11.83, 'kilogram', 'kilowatt hour'],
    ['BIODIESEL', 'Flow', 1/11.83, 'kilogram', 'kilowatt hour'],
    ['diesel', 'Other', 1/11.83, 'kilogram', 'kilowatt hour'],
    ['MOB_FREIGHT_TRAIN', 'Flow', 1, 'ton kilometer', 'ton kilometer'],
]

lifetime = [
    ['TRAIN_FREIGHT_DIESEL', 40, None],
    ['TRAIN_FREIGHT_DIESEL_LOC', None, 50],
    ['TRAIN_FREIGHT_DIESEL_WAG', None, 50],
    ['TRAIN_FREIGHT_BIODIESEL', 40, None],
    ['TRAIN_FREIGHT_BIODIESEL_LOC', None, 50],
    ['TRAIN_FREIGHT_BIODIESEL_WAG', None, 50],
]

efficiency = [
    ['TRAIN_FREIGHT_DIESEL', "['DIESEL']"],
    ['TRAIN_FREIGHT_BIODIESEL', "['BIODIESEL']"]
]

model_2025 = [
    ['TRAIN_FREIGHT_DIESEL', 'DIESEL', -0.051],
    ['TRAIN_FREIGHT_DIESEL', 'MOB_FREIGHT_TRAIN', 1],
    ['TRAIN_FREIGHT_BIODIESEL', 'BIODIESEL', -0.051],
    ['TRAIN_FREIGHT_BIODIESEL', 'MOB_FREIGHT_TRAIN', 1],
]

model_2050 = [
    ['TRAIN_FREIGHT_DIESEL', 'DIESEL', -0.045],
    ['TRAIN_FREIGHT_DIESEL', 'MOB_FREIGHT_TRAIN', 1],
    ['TRAIN_FREIGHT_BIODIESEL', 'BIODIESEL', -0.045],
    ['TRAIN_FREIGHT_BIODIESEL', 'MOB_FREIGHT_TRAIN', 1],
]

mapping_esm_flows_to_CPC = [
    ['DIESEL', "['33370: Fuel oils n.e.c.', '3337: Fuel oils n.e.c.', '33360: Gas oil', '3336: Gas oil']"],
    ['BIODIESEL', "['35491: Biodiesel', '33370: Fuel oils n.e.c.', '3337: Fuel oils n.e.c.', '33360: Gas oil', '3336: Gas oil']"],
    ['CONSTRUCTION', "['53290: Other civil engineering works', '53269: Other constructions for manufacturing', '43410: Furnace burners for liquid fuel, for pulverized solid fuel or for gas; mechanical stokers, mechanical grates, […]', '53241: Long-distance pipelines', '4951: Rail locomotives and locomotive tenders', '49533: Railway or tramway goods vans and wagons, not self-propelled', '49113: Motor cars and other motor vehicles principally designed for the transport of persons (except public-transport[…]', '53262: Power plants']"],
    ['DECOMMISSION', "['39931: Pharmaceutical waste', '39363: Waste and scrap of aluminium', '39910: Municipal waste', '391: Wastes from food and tobacco industry', '39310: Slag, dross, scalings and other waste from the manufacture of iron or steel', '39332: Waste and scrap of precious metal (except gold) or of metal clad with precious metal (except gold)', '37111: Glass in the mass, in balls (except microspheres), rods or tubes, unworked; waste and scrap of glass', '33690: Other radioactive elements and isotopes and compounds; alloys, dispersions, ceramic products and mixtures cont[…]', '39361: Waste and scrap of copper', '39380: Waste and scrap of primary cells, primary batteries and electric accumulators; spent primary cells, primary ba[…]', '39260: Used pneumatic tyres of rubber', '39950: Wastes from chemical or allied industries', '39240: Waste and scrap of paper or paperboard', '39290: Other non-metal waste or scrap', '39282: Agglomerated wood waste and scrap in forms other than pellets', '39362: Waste and scrap of nickel', '39270: Waste, parings and scrap of plastics', '39990: Other wastes n.e.c.', '39250: Waste, parings and scrap of rubber (except hard rubber) and powders and granules obtained therefrom', '3928: Sawdust and wood waste and scrap', '39283: Non-agglomerated wood waste and scrap', '39364: Waste and scrap of lead', '39365: Waste and scrap of zinc', '39366: Waste and scrap of tin']"],
]

methods = ['IPCC 2021']

impact_abbrev = [
    ["('IPCC 2021', 'climate change', 'global warming potential (GWP100)')", "kg CO2-Eq", "CC"],
]

esm_results = [
    ['TRAIN_FREIGHT_DIESEL', 30000, 10, 'CH', 2025, 2025],
    ['TRAIN_FREIGHT_BIODIESEL', 3000, 1, 'CH', 2025, 2025],
    ['TRAIN_FREIGHT_DIESEL', 10000, 3.34, 'CH', 2050, 2050],
    ['TRAIN_FREIGHT_BIODIESEL', 15000, 5, 'CH', 2050, 2050],
    ['TRAIN_FREIGHT_DIESEL', 40000, 12, 'CA-QC', 2025, 2025],
    ['TRAIN_FREIGHT_DIESEL', 10000, 3, 'CA-QC', 2050, 2050],
    ['TRAIN_FREIGHT_DIESEL', 1000, 0.3, 'CA-QC', 2050, 2025],
    ['TRAIN_FREIGHT_BIODIESEL', 20000, 6, 'CA-QC', 2050, 2050],
]

mapping = pd.DataFrame(mapping, columns=['Name', 'Type', 'Product', 'Activity'])
mapping['Database'] = 'ecoinvent-3.9.1-cutoff'
unit_conversion = pd.DataFrame(unit_conversion, columns=['Name', 'Type', 'Value', 'LCA', 'ESM'])
technology_compositions = pd.DataFrame(technology_compositions, columns=['Name', 'Type', 'Components'])
lifetime = pd.DataFrame(lifetime, columns=['Name', 'ESM', 'LCA'])
efficiency = pd.DataFrame(efficiency, columns=['Name', 'Flow'])
model_2025 = pd.DataFrame(model_2025, columns=['Name', 'Flow', 'Amount'])
model_2050 = pd.DataFrame(model_2050, columns=['Name', 'Flow', 'Amount'])
mapping_esm_flows_to_CPC = pd.DataFrame(mapping_esm_flows_to_CPC, columns=['Flow', 'CPC'])
impact_abbrev = pd.DataFrame(impact_abbrev, columns=['Impact_category', 'Unit', 'Abbrev'])
esm_results = pd.DataFrame(esm_results, columns=['Name', 'Production', 'Capacity', 'Region', 'Year', 'Year_inst'])

@pytest.mark.tags("requires_ecoinvent")
def test_workflow():
    bd.projects.set_current(BW_PROJECT_NAME)
    ei_db = Database('ecoinvent-3.9.1-cutoff')
    premise_db = Database('ecoinvent_cutoff_3.9.1_image_SSP2-L_2050', create_pickle=True)

    esm = MultiRegionalPathwayESM(
        time_steps=[
            {'year': 2025, 'model': model_2025, 'main_database': ei_db},
            {'year': 2050, 'model': model_2050, 'main_database': premise_db},
        ],
        operation_metrics_for_all_time_steps=True,
        mapping=mapping,
        unit_conversion=unit_conversion,
        lifetime=lifetime,
        efficiency=efficiency,
        technology_compositions=technology_compositions,
        mapping_esm_flows_to_CPC_cat=mapping_esm_flows_to_CPC,
        esm_db_name='Test_Workflow',
        regionalize_foregrounds=['Operation', 'Resource'],
        esm_locations=['CA-QC', 'CH'],
        locations_ranking={
            'CA-QC': ['CA-QC', 'CA', 'RNA', 'RoW', 'GLO'],
            'CH': ['CH', 'RER', 'Europe without Switzerland', 'RoW', 'GLO'],
        },
        extract_eol_from_construction=True,
        remove_double_counting_to=['Operation', 'Construction'],
    )

    esm.change_location_mapping_file()
    esm.check_inputs()
    esm.create_esm_database()

    esm_db_2025 = Database(esm.esm_db_name + '_2025')
    esm_db_2050 = Database(esm.esm_db_name + '_2050')
    assert len(esm_db_2025) == 22  # DIESEL, TRAIN_FREIGHT_DIESEL/TRAIN_FREIGHT_BIODIESEL (Operation & 2 Construction/Decommission components) x 2 regions
    assert len(esm_db_2050) == 26  # addition of operation metrique for 2023 infrastructure (2 technologies) x 2 regions
    assert len([i for i in esm_db_2025.db_as_list if i['location'] == 'CA-QC']) == 11
    assert len([i for i in esm_db_2025.db_as_list if i['location'] == 'CH']) == 11
    assert len([i for i in esm_db_2050.db_as_list if i['location'] == 'CA-QC']) == 13
    assert len([i for i in esm_db_2050.db_as_list if i['location'] == 'CH']) == 13

    act_op = [i for i in esm_db_2050.db_as_list if i['name'] == 'TRAIN_FREIGHT_DIESEL, Operation (2025)' and i['location'] == 'CA-QC'][0]
    act_constr = [i for i in esm_db_2050.db_as_list if i['name'] == 'TRAIN_FREIGHT_DIESEL_LOC, Construction' and i['location'] == 'CA-QC'][0]
    for exc in act_op['exchanges']:
        if exc['product'] in ['diesel', 'goods wagon', 'locomotive']:
            assert exc['amount'] == 0  # double-counting removal of fuel and infrastructure flows
    for exc in act_constr['exchanges']:
        if exc['product'] == 'used locomotive':
            assert exc['amount'] == 0  # double-counting removal of decommission flow

    # Life-cycle emissions
    R, _, _ = esm.compute_impact_scores(
        methods=methods,
        impact_abbrev=impact_abbrev,
        specific_lcia_abbrev=['CC'],
        contribution_analysis=None,
        req_technosphere=False,
    )

    lcia_constr_ch_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Construction')
        & (R.Region == 'CH')
        & (R.Year == 2025)
    ].Value.iloc[0]

    lcia_constr_ca_qc_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Construction')
        & (R.Region == 'CA-QC')
        & (R.Year == 2025)
    ].Value.iloc[0]

    lcia_constr_ch_2050 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Construction')
        & (R.Region == 'CH')
        & (R.Year == 2050)
    ].Value.iloc[0]

    lcia_constr_ca_qc_2050 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Construction')
        & (R.Region == 'CA-QC')
        & (R.Year == 2050)
    ].Value.iloc[0]

    assert 50.87 <= lcia_constr_ch_2025 <= 50.88
    assert 50.87 <= lcia_constr_ca_qc_2025 <= 50.88
    assert 20.59 <= lcia_constr_ch_2050 <= 20.60  # prospective assumptions
    assert 20.59 <= lcia_constr_ca_qc_2050 <= 20.60

    lcia_decom_ch_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Decommission')
        & (R.Region == 'CH')
        & (R.Year == 2025)
    ].Value.iloc[0]

    lcia_decom_ca_qc_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Decommission')
        & (R.Region == 'CA-QC')
        & (R.Year == 2025)
    ].Value.iloc[0]

    lcia_decom_ch_2050 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Decommission')
        & (R.Region == 'CH')
        & (R.Year == 2050)
    ].Value.iloc[0]

    lcia_decom_ca_qc_2050 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Decommission')
        & (R.Region == 'CA-QC')
        & (R.Year == 2050)
    ].Value.iloc[0]

    assert 1.304 <= lcia_decom_ch_2025 <= 1.305
    assert 0.6939 <= lcia_decom_ca_qc_2025 <= 0.6940
    assert 1.293 <= lcia_decom_ch_2050 <= 1.294
    assert 0.6869 <= lcia_decom_ca_qc_2050 <= 0.6870

    lcia_op_ch_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Operation')
        & (R.Region == 'CH')
        & (R.Year == 2025)
    ].Value.iloc[0]

    lcia_op_ca_qc_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Operation')
        & (R.Region == 'CA-QC')
        & (R.Year == 2025)
    ].Value.iloc[0]

    lcia_op_ch_2050 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Operation')
        & (R.Region == 'CH')
        & (R.Year == 2050)
        & (R.Year_inst == 2050)
    ].Value.iloc[0]

    lcia_op_ca_qc_2050 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Operation')
        & (R.Region == 'CA-QC')
        & (R.Year == 2050)
        & (R.Year_inst == 2050)
    ].Value.iloc[0]

    lcia_op_ch_2050_inst_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Operation')
        & (R.Region == 'CH')
        & (R.Year == 2050)
        & (R.Year_inst == 2025)
    ].Value.iloc[0]

    lcia_op_ca_qc_2050_inst_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R.Type == 'Operation')
        & (R.Region == 'CA-QC')
        & (R.Year == 2050)
        & (R.Year_inst == 2025)
    ].Value.iloc[0]

    assert 0.02825 <= lcia_op_ch_2025 <= 0.02826
    assert 0.02825 <= lcia_op_ca_qc_2025 <= 0.02826
    assert 0.01901 <= lcia_op_ch_2050_inst_2025 <= 0.01902  # prospective assumptions
    assert 0.01901 <= lcia_op_ca_qc_2050_inst_2025 <= 0.01902
    assert 0.01668 <= lcia_op_ch_2050 <= 0.01669  # efficiency correction is applied (different 2025 vs 2050)
    assert 0.01668 <= lcia_op_ca_qc_2050 <= 0.01669

    lcia_res_ch_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'DIESEL')
        & (R.Type == 'Resource')
        & (R.Region == 'CH')
        & (R.Year == 2025)
    ].Value.iloc[0]

    lcia_res_ca_qc_2025 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'DIESEL')
        & (R.Type == 'Resource')
        & (R.Region == 'CA-QC')
        & (R.Year == 2025)
    ].Value.iloc[0]

    lcia_res_ch_2050 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'DIESEL')
        & (R.Type == 'Resource')
        & (R.Region == 'CH')
        & (R.Year == 2050)
    ].Value.iloc[0]

    lcia_res_ca_qc_2050 = R[
        (R.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R.Name == 'DIESEL')
        & (R.Type == 'Resource')
        & (R.Region == 'CA-QC')
        & (R.Year == 2050)
    ].Value.iloc[0]

    assert 0.06935 <= lcia_res_ca_qc_2025 <= 0.06936
    assert 0.06042 <= lcia_res_ca_qc_2050 <= 0.06043  # prospective assumptions
    assert 0.08711 <= lcia_res_ch_2025 <= 0.08712  # different due to foreground regionalization
    assert 0.06010 <= lcia_res_ch_2050 <= 0.06011

    # Direct emissions
    R_direct, _, _ = esm.compute_impact_scores(
        assessment_type="direct emissions",
        methods=methods,
        impact_abbrev=impact_abbrev,
        specific_lcia_abbrev=['CC'],
        contribution_analysis=None,
        req_technosphere=False,
    )

    lcia_direct_ch_2025 = R_direct[
        (R_direct.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R_direct.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R_direct.Region == 'CH')
        & (R_direct.Year == 2025)
    ].Value.iloc[0]

    lcia_direct_ca_qc_2025 = R_direct[
        (R_direct.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R_direct.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R_direct.Region == 'CA-QC')
        & (R_direct.Year == 2025)
    ].Value.iloc[0]

    lcia_direct_ch_2050 = R_direct[
        (R_direct.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R_direct.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R_direct.Region == 'CH')
        & (R_direct.Year == 2050)
        & (R_direct.Year_inst == 2050)
    ].Value.iloc[0]

    lcia_direct_ca_qc_2050 = R_direct[
        (R_direct.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R_direct.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R_direct.Region == 'CA-QC')
        & (R_direct.Year == 2050)
        & (R_direct.Year_inst == 2050)
    ].Value.iloc[0]

    lcia_direct_ch_2050_inst_2025 = R_direct[
        (R_direct.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R_direct.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R_direct.Region == 'CH')
        & (R_direct.Year == 2050)
        & (R_direct.Year_inst == 2025)
        ].Value.iloc[0]

    lcia_direct_ca_qc_2050_inst_2025 = R_direct[
        (R_direct.Impact_category == ('IPCC 2021', 'climate change', 'global warming potential (GWP100)'))
        & (R_direct.Name == 'TRAIN_FREIGHT_DIESEL')
        & (R_direct.Region == 'CA-QC')
        & (R_direct.Year == 2050)
        & (R_direct.Year_inst == 2025)
        ].Value.iloc[0]

    assert 0.01368 <= lcia_direct_ch_2025 <= 0.01369
    assert 0.01368 <= lcia_direct_ca_qc_2025 <= 0.01369
    assert 0.01368 <= lcia_direct_ch_2050_inst_2025 <= 0.01369
    assert 0.01368 <= lcia_direct_ca_qc_2050_inst_2025 <= 0.01369
    assert 0.01135 <= lcia_direct_ch_2050 <= 0.01136  # efficiency correction is applied (different 2025 vs 2050)
    assert 0.01135 <= lcia_direct_ca_qc_2050 <= 0.01136

    esm.create_new_database_with_esm_results(
        esm_results=esm_results,
        write_database=True,
        remove_background_construction_flows=False,
        harmonize_efficiency_with_esm=True,
        harmonize_capacity_factor_with_esm=True,
    )

    esm_result_db_2025 = Database(esm.esm_db_name + '_results_2025')
    esm_result_db_2050 = Database(esm.esm_db_name + '_results_2050')

    market_ch_2025 = [i for i in esm_result_db_2025.db_as_list if i['name'] == 'market for transport, freight train' and i['location'] == 'CH'][0]
    market_ca_qc_2025 = [i for i in esm_result_db_2025.db_as_list if i['name'] == 'market for transport, freight train' and i['location'] == 'CA-QC'][0]
    market_ch_2050 = [i for i in esm_result_db_2050.db_as_list if i['name'] == 'market for transport, freight train' and i['location'] == 'CH'][0]
    market_ca_qc_2050 = [i for i in esm_result_db_2050.db_as_list if i['name'] == 'market for transport, freight train' and i['location'] == 'CA-QC'][0]

    assert len([i for i in market_ch_2025['exchanges'] if i['amount'] != 0]) == 3  # production flow and technosphere flows
    assert len([i for i in market_ca_qc_2025['exchanges'] if i['amount'] != 0]) == 2
    assert len([i for i in market_ch_2050['exchanges'] if i['amount'] != 0]) == 3
    assert len([i for i in market_ca_qc_2050['exchanges'] if i['amount'] != 0]) == 4

    for exc in market_ch_2025['exchanges']:
        if 'TRAIN_FREIGHT_DIESEL' in exc['name']:
            assert round(exc['amount'] - 30000 / (30000 + 3000), 6) == 0
        elif 'TRAIN_FREIGHT_BIODIESEL' in exc['name']:
            assert round(exc['amount'] - 3000 / (30000 + 3000), 6) == 0

    for exc in market_ca_qc_2025['exchanges']:
        if 'TRAIN_FREIGHT_DIESEL' in exc['name']:
            assert exc['amount'] == 1

    for exc in market_ch_2050['exchanges']:
        if 'TRAIN_FREIGHT_DIESEL, 2050' in exc['name']:
            assert round(exc['amount'] - 10000 / (10000 + 15000), 6) == 0
        elif 'TRAIN_FREIGHT_BIODIESEL, 2050' in exc['name']:
            assert round(exc['amount'] - 15000 / (10000 + 15000), 6) == 0

    for exc in market_ca_qc_2050['exchanges']:
        if 'TRAIN_FREIGHT_DIESEL, 2050' in exc['name']:
            assert round(exc['amount'] - 10000 / (10000 + 1000 + 20000), 6) == 0
        elif 'TRAIN_FREIGHT_DIESEL, 2025' in exc['name']:
            assert round(exc['amount'] - 1000 / (10000 + 1000 + 20000), 6) == 0
        elif 'TRAIN_FREIGHT_BIODIESEL, 2050' in exc['name']:
            assert round(exc['amount'] - 20000 / (10000 + 1000 + 20000), 6) == 0