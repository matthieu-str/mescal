import pandas as pd
import ast
import copy
import time
import logging
from pathlib import Path
from .modify_inventory import *
from .database import Database, Dataset
from .utils import random_code
import re


class ESM:
    """
    Class that represents the ESM database, that can be modified with double-counting removal, regionalization,
    efficiency differences correction, and lifetime differences correction. LCA indicators can then be computed
    from it. And results from the ESM can be added back to the LCI database.
    """

    # Class variables
    best_loc_in_ranking = {}  # dictionary to store the best location for each activity

    def __init__(
            self,
            # Mandatory inputs
            mapping: pd.DataFrame,
            model: pd.DataFrame,
            unit_conversion: pd.DataFrame,
            mapping_esm_flows_to_CPC_cat: pd.DataFrame,
            main_database: Database,
            esm_db_name: str,

            # Optional inputs
            main_database_name: str = None,
            biosphere_db_name: str = 'biosphere3',
            technology_compositions: pd.DataFrame = None,
            results_path_file: str = 'results/',
            tech_specifics: pd.DataFrame = None,
            regionalize_foregrounds: str | list[str] = None,
            accepted_locations: list[str] = None,
            esm_location: str = 'GLO',
            locations_ranking: list[str] = None,
            spatialized_biosphere_db: Database = None,
            efficiency: pd.DataFrame = None,
            lifetime: pd.DataFrame = None,
            max_depth_double_counting_search: int = 10,
            stop_background_search_when_first_flow_found: bool = False,
            esm_end_use_demands: list[str] = None,
            remove_double_counting_to: list[str] = None,
            extract_eol_from_construction: bool = False,
            carbon_content: pd.DataFrame = None,
            co2_flows: list[str] = None,
    ):
        """
        Initialize the ESM database creation

        :param mapping: mapping between the ESM resources, technologies (operation and construction) and flows,
            and the LCI database activities
        :param model: dataframe containing the inputs and outputs of each technology in the ESM
        :param unit_conversion: dataframe containing unit conversion factors for all ESM technologies, resources and
            flows
        :param tech_specifics: dataframe containing the specific requirements (if any) of the ESM technologies
        :param technology_compositions: dataframe containing (if any) the compositions of technologies
        :param mapping_esm_flows_to_CPC_cat: mapping between ESM flows and CPC categories
        :param main_database: main LCI database, e.g., ecoinvent or premise database (with CPC categories)
        :param esm_db_name: name of the ESM database to be written in Brightway
        :param main_database_name: name of the main database (e.g., 'ecoinvent-3.9.1-cutoff') if main_database
            is an aggregation of the main database and complementary databases
        :param biosphere_db_name: name of the (not spatialized) biosphere database. Default is 'biosphere3'.
        :param results_path_file: path to your result folder. Default is 'results/'.
        :param regionalize_foregrounds: list of types of LCI datasets that will be subject to the foreground
            regionalization process. Can be 'Operation', 'Construction', 'Decommission', 'Resource', or a list of these.
            Set to 'all' to regionalize all types of datasets. Default is None (no regionalization).
        :param accepted_locations: list of ecoinvent locations to keep without modification in case of regionalization.
            Default is None (only the esm_location is accepted).
        :param esm_location: ecoinvent location corresponding to the geographical scope of the ESM
        :param locations_ranking: ranking of the preferred ecoinvent locations in case of regionalization
        :param spatialized_biosphere_db: spatialized biosphere database
        :param efficiency: dataframe containing the ESM technologies to correct regarding efficiency differences
            between the ESM and LCI database
        :param lifetime: dataframe containing the lifetime of the ESM technologies
        :param max_depth_double_counting_search: maximum recursion depth of the double-counting background search
            algorithm. Default is 10.
        :param stop_background_search_when_first_flow_found: if True, the background search for double-counting removal
            (only applied to 'Background search' technologies in tech_specifics) stops once a flow of the targeted
            category is found. If False, the background search continues until all flows of the targeted category are
            found within the given number of background layers to explore.
        :param esm_end_use_demands: list of end-use demand categories for the ESM, needed for double-counting removal
            on construction and resource datasets
        :param remove_double_counting_to: list of phases to apply double-counting removal to, can be 'Operation',
            'Construction', 'Decommission', and/or 'Resource'. Default is ['Operation'].
        :param extract_eol_from_construction: if True, the end-of-life flows are set to zero in the construction
            dataset, and they are used to build the decommission dataset of the technology.
        :param: carbon_content: carbon content of the flows of the ESM. If provided, carbon imbalance issues will be
            solved.
        :param co2_flows: ESM flows of CO2 used as a product, i.e., CO2 consumed by a process (input) or captured/stored
            CO2 (output). They are accounted in the carbon balance like other inputs and products, but are never
            emissions. Any imbalance they cause (e.g., storage leak, losses in CO2 conversion) is corrected with CO2 only,
            not with CO or CH4. Default: flows of the carbon_content file starting with 'CO2'.
        """

        # set up logging tool
        self.logger = logging.getLogger('Mescal')
        self.logger.setLevel(logging.INFO)
        self.logger.handlers = []
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        ch = logging.StreamHandler()
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)
        self.logger.propagate = False

        self.mapping = mapping
        self.model = model
        self.tech_specifics = tech_specifics if tech_specifics is not None \
            else pd.DataFrame(columns=['Name', 'Specifics', 'Amount'])
        self.technology_compositions = technology_compositions if technology_compositions is not None \
            else pd.DataFrame(columns=['Name', 'Components', 'Type'])
        if 'Type' not in self.technology_compositions.columns:  # assume all compositions are of type Construction if not specified
            self.technology_compositions['Type'] = len(self.technology_compositions) * ['Construction']
        self.mapping_esm_flows_to_CPC_cat = mapping_esm_flows_to_CPC_cat
        self.main_database = main_database
        self.main_database_name = main_database_name if main_database_name is not None else \
            (main_database.db_names if type(main_database.db_names) is str else main_database.db_names[0])
        self.biosphere_db_name = biosphere_db_name
        self.esm_db_name = esm_db_name
        self.results_path_file = results_path_file
        self.regionalize_foregrounds = [] if regionalize_foregrounds is None \
            else (['Operation', 'Construction', 'Decommission', 'Resource'] if regionalize_foregrounds == 'all'
                  else (regionalize_foregrounds if isinstance(regionalize_foregrounds, list) else [regionalize_foregrounds]))
        self.accepted_locations = accepted_locations if accepted_locations is not None else [esm_location]
        self.esm_location = esm_location
        self.locations_ranking = locations_ranking
        self.spatialized_database = True if spatialized_biosphere_db is not None else False
        self.spatialized_biosphere_db = spatialized_biosphere_db
        self.efficiency = efficiency
        self.unit_conversion = unit_conversion
        self.lifetime = lifetime
        self.max_depth_double_counting_search = max_depth_double_counting_search
        self.stop_background_search_when_first_flow_found = stop_background_search_when_first_flow_found
        self.esm_end_use_demands = esm_end_use_demands if esm_end_use_demands is not None else []
        self.remove_double_counting_to = remove_double_counting_to if remove_double_counting_to is not None else ['Operation']
        self.extract_eol_from_construction = extract_eol_from_construction
        self.carbon_content = carbon_content
        self.co2_flows = co2_flows

        # Initialize attributes used within mescal
        self.df_flows_set_to_zero = None
        self.double_counting_removal_amount = None
        self.df_activities_subject_to_double_counting = None
        self.esm_results_db_name = self.esm_db_name + '_results'
        self.biosphere_db = None
        self.pathway = False
        self.operation_metrics_for_all_time_steps = False
        self.year = None
        self.list_of_years = [None]
        self.esm_db = None
        self.tech_to_remove_layers = None
        self.efficiency_differences_report = None
        self.products_without_a_cpc_category = set()
        self.resources_without_unit_conversion_factor = set()
        self.locations_list = list(set([i['location'] for i in self.main_database.db_as_list]))
        self.added_decom_to_input_data = False
        self.missing_construction_flow = None
        self.missing_input_flow_dict = None
        self.multi_regional = False


    def __repr__(self):
        n_tech = self.mapping[(self.mapping['Type'] == 'Construction') | (self.mapping['Type'] == 'Decommission')
                              | (self.mapping['Type'] == 'Operation')].shape[0]
        n_res = self.mapping[self.mapping['Type'] == 'Resource'].shape[0]
        return f"ESM Database with {n_tech} LCI datasets for technologies and {n_res} LCI datasets for resources"

    @property
    def mapping_op(self):
        mapping_op = self.mapping[self.mapping['Type'] == 'Operation']
        model_pivot = self.model.pivot(index='Name', columns='Flow', values='Amount').reset_index()
        model_pivot.fillna(0, inplace=True)
        mapping_op = pd.merge(mapping_op, model_pivot, on='Name', how='left')
        mapping_op['CONSTRUCTION'] = 0
        mapping_op['DECOMMISSION'] = 0
        mapping_op = self._add_technology_specifics(mapping_op)
        return mapping_op

    @property
    def mapping_constr(self):
        return self.mapping[self.mapping['Type'] == 'Construction']

    @property
    def mapping_decom(self):
        return self.mapping[self.mapping['Type'] == 'Decommission']

    @property
    def mapping_infra(self):
        return self.mapping[self.mapping['Type'].isin(['Construction', 'Decommission'])]

    @property
    def mapping_tech(self):
        return self.mapping[self.mapping['Type'].isin(['Operation', 'Construction', 'Decommission'])]

    @property
    def mapping_res(self):
        return self.mapping[self.mapping['Type'] == 'Resource']

    @property
    def activities_background_search(self):
        return {
            'Operation': list(self.tech_specifics[self.tech_specifics.Specifics == 'Background search'].Name),
            'Construction': list(self.tech_specifics[self.tech_specifics.Specifics == 'Background search (construction)'].Name),
            'Decommission': list(self.tech_specifics[self.tech_specifics.Specifics == 'Background search (decommission)'].Name),
            'Resource': list(self.tech_specifics[self.tech_specifics.Specifics == 'Background search (resource)'].Name),
        }

    @property
    def background_search_act(self):
        background_search_act = {}
        for phase in ['Operation', 'Construction', 'Decommission', 'Resource']:
            background_search_act[phase] = {}
            for tech in self.activities_background_search[phase]:
                background_search_act[phase][tech] = int(self.tech_specifics[self.tech_specifics.Name == tech].Amount.iloc[0])
        return background_search_act

    @property
    def no_construction_list(self):
        return [tech for tech in self.mapping_tech.Name.unique() if
                (tech not in self.mapping_constr.Name.unique())
                & (tech not in self.technology_compositions[self.technology_compositions.Type == 'Construction'].Name.unique())
                ]

    @property
    def no_decommission_list(self):
        return [tech for tech in self.mapping_tech.Name.unique() if
                (tech not in self.mapping_decom.Name.unique())
                & (tech not in self.technology_compositions[self.technology_compositions.Type == 'Decommission'].Name.unique())
                ]

    @property
    def no_background_search_list(self):
        return {
            'Operation': list(self.tech_specifics[self.tech_specifics.Specifics == 'No background search'].Name),
            'Construction': list(self.tech_specifics[self.tech_specifics.Specifics == 'No background search (construction)'].Name),
            'Decommission': list(self.tech_specifics[self.tech_specifics.Specifics == 'No background search (decommission)'].Name),
            'Resource': list(self.tech_specifics[self.tech_specifics.Specifics == 'No background search (resource)'].Name),
        }

    @property
    def no_double_counting_removal_list(self):
        return {
            'Operation': list(self.tech_specifics[self.tech_specifics.Specifics == 'No double-counting removal'].Name),
            'Construction': list(self.tech_specifics[self.tech_specifics.Specifics == 'No double-counting removal (construction)'].Name),
            'Decommission': list(self.tech_specifics[self.tech_specifics.Specifics == 'No double-counting removal (decommission)'].Name),
            'Resource': list(self.tech_specifics[self.tech_specifics.Specifics == 'No double-counting removal (resource)'].Name),
        }

    @property
    def import_export_list(self):
        return list(self.tech_specifics[self.tech_specifics.Specifics == 'Import/Export'].Name)

    # Import methods from other files
    from .regionalization import (
        _regionalize_activity_foreground,
        _change_location_activity,
        change_location_mapping_file
    )
    from .double_counting import (
        _double_counting_removal,
        _background_search,
        validation_double_counting,
        background_double_counting_removal,
    )
    from .impact_assessment import (
        compute_impact_scores,
        _get_impact_categories,
        _is_empty,
        _aggregate_direct_emissions_activities,
        validation_direct_carbon_emissions,
        compute_territorial_impact_scores,
    )
    from .adapt_efficiency import (
        _correct_esm_and_lca_efficiency_differences,
        _get_esm_input_quantity,
        _get_esm_input_unit,
        _get_lca_input_flow_unit_or_product,
        _adapt_flows_to_efficiency_difference,
        _get_lca_input_quantity,
        _basic_unit_conversion,
    )
    from .esm_back_to_lca import (
        create_new_database_with_esm_results,
        _create_or_modify_activity_from_esm_results,
        _replace_mobility_end_use_type,
        connect_esm_results_to_database,
        _correct_esm_and_lca_capacity_factor_differences,
    )
    from .normalization import normalize_lca_metrics
    from .generate_lcia_obj_ampl import generate_mod_file_ampl
    from .decommission import _add_decommission_datasets
    from .carbon_balance import _solve_carbon_balance

    def clean_inputs(self) -> None:
        """
        Based on the content of the mapping and model files, other input dataframes are cleaned to keep only the
        relevant rows.

        :return: None
        """
        mapping_names = list(self.mapping.Name.unique())
        flow_names = list(self.model.Flow.unique())

        self.unit_conversion = self.unit_conversion[
            ((self.unit_conversion.Type.isin(['Operation', 'Construction', 'Decommission', 'Resource'])
             & self.unit_conversion.Name.isin(mapping_names)))
            | ((self.unit_conversion.Type == 'Flow') & self.unit_conversion.Name.isin(flow_names))
            | (self.unit_conversion.Type == 'Other')
        ].reset_index(drop=True)

        if self.efficiency is not None:
            self.efficiency = self.efficiency[self.efficiency.Name.isin(mapping_names)].reset_index(drop=True)
            if len(self.efficiency) == 0:
                self.efficiency = None

        if self.lifetime is not None:
            self.lifetime = self.lifetime[self.lifetime.Name.isin(mapping_names)].reset_index(drop=True)
            if len(self.lifetime) == 0:
                self.lifetime = None

        if self.technology_compositions is not None:
            self.technology_compositions = self.technology_compositions[
                self.technology_compositions.Name.isin(mapping_names)
            ].reset_index(drop=True)

    def check_inputs(self) -> None:
        """
        Check if the inputs are consistent and send feedback to the user

        :return: None
        """
        # Check if the inputs are consistent
        main_database_name = self.main_database_name
        main_database = self.main_database
        biosphere_db_name = self.biosphere_db_name
        model = self.model
        mapping = self.mapping
        mapping_esm_flows_to_CPC_cat = self.mapping_esm_flows_to_CPC_cat
        unit_conversion = self.unit_conversion
        efficiency = self.efficiency
        lifetime = self.lifetime
        techno_compositions = self.technology_compositions
        tech_specifics = self.tech_specifics
        carbon_content = self.carbon_content

        no_warning = True

        if main_database_name not in list(bd.databases):
            no_warning = False
            self.logger.error(f"Main database {main_database_name} not found in your brightway project")

        if biosphere_db_name not in list(bd.databases):
            no_warning = False
            self.logger.error(f"Biosphere database {biosphere_db_name} not found in your brightway project")

        if self.regionalize_foregrounds != [] and self.locations_ranking is None:
            no_warning = False
            self.logger.error("Please provide a locations ranking (locations_ranking) for the foreground "
                              "regionalization process")

        dict_df_names = {
            'model': model,
            'mapping': mapping,
            'mapping_esm_flows_to_CPC_cat': mapping_esm_flows_to_CPC_cat,
            'unit_conversion': unit_conversion,
            'efficiency': efficiency,
            'lifetime': lifetime,
            'tech_specifics': tech_specifics,
            'technology_compositions': techno_compositions,
            'carbon_content': carbon_content,
        }

        try:
            self.technology_compositions.Components = self.technology_compositions.Components.apply(ast.literal_eval)
        except ValueError:
            pass

        # Check for duplicates in all dataframes
        for df_name, df in dict_df_names.items():
            if df is None or len(df) == 0:
                continue
            if df_name == 'technology_compositions':
                df['Components_tuple_temp'] = df.Components.apply(tuple)
                if df.duplicated(subset=['Name', 'Components_tuple_temp', 'Type']).any():
                    no_warning = False
                    self.logger.warning(f"There are duplicates in the {df_name} dataframe. Please check your inputs.")
                df.drop(columns=['Components_tuple_temp'], inplace=True)
            else:
                if df.duplicated().any():
                    no_warning = False
                    self.logger.warning(f"There are duplicates in the {df_name} dataframe. Please check your inputs.")

        # Check if the technologies and resources in the model file are in the mapping file
        set_in_model_and_not_in_mapping = set()
        for tech_or_res in list(model.Name.unique()):
            if tech_or_res not in list(mapping[mapping.Type.isin(['Operation', 'Construction', 'Decommission', 'Resource'])].Name):
                set_in_model_and_not_in_mapping.add(tech_or_res)
        if len(set_in_model_and_not_in_mapping) > 0:
            no_warning = False
            self.logger.warning(
                f"List of technologies or resources that are in the model file but not in the mapping file. "
                f"Their impact scores will be set to the default value: {sorted(set_in_model_and_not_in_mapping)}"
            )

        # Check if the technologies and resources in the mapping file are in the model file
        set_in_mapping_and_not_in_model = set()
        list_subcomponents = [x for xs in list(techno_compositions.Components) for x in xs]
        for tech_or_res in list(mapping[mapping.Type.isin(['Operation', 'Construction', 'Decommission', 'Resource'])].Name):
            if tech_or_res not in list(model.Name.unique()):
                if tech_or_res in list_subcomponents:
                    pass
                else:
                    set_in_mapping_and_not_in_model.add(tech_or_res)
        if len(set_in_mapping_and_not_in_model) > 0:
            no_warning = False
            self.logger.warning(
                f"List of technologies or resources that are in the mapping file but not in the model file "
                f"(this will not be a problem in the workflow): {sorted(set_in_mapping_and_not_in_model)}"
            )

        # Check if the technologies and resources in the mapping file are in the unit conversion file
        set_in_mapping_and_not_in_unit_conversion = set()
        for tech_or_res in list(mapping[mapping.Type.isin(['Operation', 'Construction', 'Decommission', 'Resource'])].Name):
            if tech_or_res not in list(unit_conversion[unit_conversion.Type.isin(['Operation', 'Construction', 'Decommission', 'Resource'])].Name):
                set_in_mapping_and_not_in_unit_conversion.add(tech_or_res)
        if len(set_in_mapping_and_not_in_unit_conversion) > 0:
            self.logger.warning(
                f"List of technologies or resources that are in the mapping file but not in the unit conversion file. "
                f"It might be an issue if unit conversions are required during the impact assessment step: "
                f"{sorted(set_in_mapping_and_not_in_unit_conversion)}"
            )

        # Check if the flows in the mapping file are in the unit conversion file
        set_flows_in_mapping_and_not_in_unit_conversion = set()
        for flow in list(mapping[mapping.Type == 'Flow'].Name):
            if flow not in list(unit_conversion[unit_conversion.Type == 'Flow'].Name):
                set_flows_in_mapping_and_not_in_unit_conversion.add(flow)
        if len(set_flows_in_mapping_and_not_in_unit_conversion) > 0:
            self.logger.warning(
                f"List of flows that are in the mapping file but not in the unit conversion file. "
                f"It might be an issue if unit conversions are required during the efficiency correction step: "
                f"{sorted(set_flows_in_mapping_and_not_in_unit_conversion)}"
            )

        # Check if the flows in the model file are in the ESM flows - CPC mapping file
        set_flows_not_in_mapping_esm_flows_to_CPC_cat = set()
        for flow in list(model.Flow.unique()):
            if ((flow not in list(mapping_esm_flows_to_CPC_cat.Flow))  # Flow not in the mapping file
                    & (len(model[(model.Flow == flow) & (model.Amount < 0)]) > 0)):  # Flow used as an input
                set_flows_not_in_mapping_esm_flows_to_CPC_cat.add(flow)
        if len(set_flows_not_in_mapping_esm_flows_to_CPC_cat) > 0:
            no_warning = False
            self.logger.warning(
                f"List of flows that are in the model file but not in the ESM flows to CPC mapping file. "
                f"It might be an issue for double counting if these flows are inputs of some ESM technologies: "
                f"{sorted(set_flows_not_in_mapping_esm_flows_to_CPC_cat)}"
            )

        # Check if LCA units are coherent between unit conversion file and LCI database
        mapping_and_units = pd.merge(unit_conversion, mapping, on=['Name', 'Type'])
        mapping_and_units['LCA_db'] = mapping_and_units.apply(
            lambda x: [i['unit'] for i in main_database.db_as_list if
                       i['name'] == x['Activity']
                       and i['reference product'] == x['Product']
                       and i['location'] == x['Location']
                       ][0],
            axis=1)
        list_mismatched_units = mapping_and_units[
            mapping_and_units['LCA'] != mapping_and_units['LCA_db']
        ][['Name', 'Type', 'LCA', 'LCA_db']].values.tolist()
        if len(list_mismatched_units) > 0:
            no_warning = False
            self.logger.warning(
                "List of technologies or resources that have a different unit in the unit conversion file and in the "
                f"LCI database. Please check your inputs [Name, Type, Your LCA unit, LCA unit in the database]: {list_mismatched_units}"
            )

        if lifetime is not None:
            # Check if the technologies in the mapping file are in the lifetime file
            set_in_mapping_and_not_in_lifetime = set()
            for tech in list(mapping[mapping.Type.isin(['Construction', 'Decommission'])].Name):
                if tech not in list(lifetime.Name):
                    set_in_mapping_and_not_in_lifetime.add(tech)
            if len(set_in_mapping_and_not_in_lifetime) > 0:
                no_warning = False
                self.logger.warning(
                    f"List of technologies that are in the mapping file but not in the lifetime file. "
                    f"Please add the missing technologies or remove the lifetime file: "
                    f"{sorted(set_in_mapping_and_not_in_lifetime)}"
                )
            # Check if there is no missing data in the lifetime file
            components_list = [item for comp in self.technology_compositions.Components for item in comp]
            main_tech_list = list(self.technology_compositions.Name.unique())
            tech_list = list(mapping[mapping.Type.isin(['Construction', 'Decommission'])].Name.unique())
            tech_with_no_lca_lt = list(lifetime[lifetime.LCA.isnull()].Name)
            tech_with_no_esm_lt = list(lifetime[lifetime.ESM.isnull()].Name)
            tech_with_no_lca_lt_warning = [tech for tech in tech_with_no_lca_lt if tech not in main_tech_list and tech in tech_list]
            tech_with_no_esm_lt_error = [tech for tech in tech_with_no_esm_lt if tech not in components_list and tech in tech_list]
            if len(tech_with_no_lca_lt_warning) > 0:
                no_warning = False
                self.logger.warning(
                    "Some technologies have no lifetime value for LCA in the lifetime file. Therefore, lifetime "
                    "harmonization with the ESM will not be performed during the LCIA phase and capacity factor "
                    "harmonization during the feedback of ESM results will not be performed either for those "
                    f"technologies: {tech_with_no_lca_lt_warning}")
            if len(tech_with_no_esm_lt_error) > 0:
                no_warning = False
                self.logger.error(
                    "Some technologies have no lifetime value for ESM in the lifetime file. Please add an ESM lifetime "
                    f"value for the following technologies: {tech_with_no_esm_lt_error}")

        if efficiency is not None:
            # Check if the technologies in the efficiency file are in the mapping file and the model file
            set_in_efficiency_and_not_in_mapping = set()
            for tech in list(efficiency.Name):
                if tech not in list(mapping[mapping.Type == 'Operation'].Name):
                    set_in_efficiency_and_not_in_mapping.add(tech)
            if len(set_in_efficiency_and_not_in_mapping) > 0:
                no_warning = False
                self.logger.warning(
                    f"List of technologies that are in the efficiency file but not in the mapping file "
                    f"(this will not be a problem in the workflow): {sorted(set_in_efficiency_and_not_in_mapping)}"
                )

            set_in_efficiency_and_not_in_model = set()
            for tech in list(efficiency.Name):
                if tech not in list(model.Name):
                    set_in_efficiency_and_not_in_model.add(tech)
            if len(set_in_efficiency_and_not_in_model) > 0:
                no_warning = False
                self.logger.warning(
                    f"List of technologies that are in the efficiency file but not in the model file. You should "
                    f"remove these technologies from the efficiency file, as the efficiency in the model cannot be "
                    f"retrieved: {sorted(set_in_efficiency_and_not_in_model)}"
                )

        # Check if the technologies in the tech_specifics file are in the mapping file
        set_in_tech_specifics_and_not_in_mapping = set()
        for tech in list(tech_specifics.Name):
            if tech not in list(mapping.Name):
                set_in_tech_specifics_and_not_in_mapping.add(tech)
        if len(set_in_tech_specifics_and_not_in_mapping) > 0:
            no_warning = False
            self.logger.warning(
                f"List of technologies that are in the tech_specifics file but not in the mapping file "
                f"(this will not be a problem in the workflow): {sorted(set_in_tech_specifics_and_not_in_mapping)}"
            )

        # Check that sub-technologies in the technology_compositions file are in the mapping file
        set_sub_techs_not_in_mapping = [
            sub_tech for sub_tech_list in self.technology_compositions.Components for sub_tech in sub_tech_list
            if sub_tech not in list(mapping[mapping.Type.isin(['Construction', 'Decommission'])].Name.unique())
        ]
        if len(set_sub_techs_not_in_mapping) > 0:
            set_sub_techs_not_in_mapping = set(set_sub_techs_not_in_mapping)
            no_warning = False
            self.logger.warning(
                f"List of sub-technologies that are in the technology_compositions file but not in the mapping file "
                f"(this will not be a problem in the workflow): {sorted(set_sub_techs_not_in_mapping)}"
            )

        # Check if all ESM flows are in the carbon_content file
        if carbon_content is not None:
            flows_list = list(model.Flow.unique())
            flows_in_carbon_content = list(carbon_content.Flow.unique())
            missing_flows = [i for i in flows_list if i not in flows_in_carbon_content]
            if len(missing_flows) > 0:
                no_warning = False
                self.logger.warning("List of flows that are in the mapping file but not in the carbon_content file. "
                                    f"Their carbon content will be ignored: {missing_flows}. If your ESM has a flow for "
                                    "CO2 emissions, it should be ignored.")

            carbon_emission_flows = [
                'Carbon dioxide, fossil',
                'Carbon dioxide, biogenic',
                'Carbon monoxide, fossil',
                'Carbon monoxide, biogenic',
                'Methane, fossil',
                'Methane, biogenic',
            ]
            missing_carbon_flows = [i for i in carbon_emission_flows if i not in flows_in_carbon_content]
            if len(missing_carbon_flows) > 0:
                no_warning = False
                self.logger.warning(f'The following carbon flows are missing from your carbon_content dataframe: {missing_carbon_flows}')

        if no_warning:
            self.logger.info("All input checks passed successfully.")

    def create_esm_database(
            self,
            return_database: bool = False,
            write_database: bool = True,
            write_double_counting_removal_reports: bool = True,
    ) -> Database | None:
        """
        Create the ESM database after double counting removal. Three csv files summarizing the double-counting removal
        process are automatically saved in the results folder: double_counting_removal.csv (amount of removed
        flows and number of flows set to zero), removed_flows_list.csv (specific activities in which the flows were
        removed), and validation_double_counting.csv (comparing amounts of removed flows in LCI datasets with amounts
        present in the ESM).

        :param return_database: if True, return the ESM database as a mescal.Database object
        :param write_database: if True, write the ESM database to Brightway
        :param write_double_counting_removal_reports: if True, write the double-counting removal reports in the results
            folder
        :return: the ESM database if return_database is True, None otherwise
        """

        try:
            self.technology_compositions.Components = self.technology_compositions.Components.apply(ast.literal_eval)
        except ValueError:
            pass

        if (self.efficiency is not None) & (self.unit_conversion is None):
            raise ValueError('Unit conversion file is needed for efficiency differences correction. Please provide it.')

        if write_database is False and return_database is False:
            raise ValueError('Please set either return_database or write_database to True.')

        if write_database is False and len(self.tech_specifics) > 0 and not self.multi_regional:
            self.logger.warning('Some of the changes from tech_specifics.csv will not be applied as the ESM database '
                                'will not be written to brightway (write_database is False).')

        if self.regionalize_foregrounds != [] and self.locations_ranking is None:
            raise ValueError("Please provide a locations ranking (locations_ranking) for the foreground regionalization "
                             "process")

        if self.carbon_content is not None:
            carbon_emission_flows = [
                'Carbon dioxide, fossil',
                'Carbon dioxide, biogenic',
                'Carbon monoxide, fossil',
                'Carbon monoxide, biogenic',
                'Methane, fossil',
                'Methane, biogenic',
            ]

            missing_carbon_flows = [i for i in carbon_emission_flows if i not in self.carbon_content.Flow.unique()]
            if len(missing_carbon_flows) > 0:
                raise ValueError(f'The following carbon flows are missing from your carbon_content dataframe: {missing_carbon_flows}')

            missing_carbon_types = self.carbon_content[(self.carbon_content.carbon_content != 0) & self.carbon_content.Type.isna()]
            if len(missing_carbon_types) > 0:
                raise ValueError(f'A carbon type must be added to the following flows: {missing_carbon_types.Flow.unique()}')

            all_carbon_types = list(self.carbon_content[(self.carbon_content.carbon_content != 0)].Type.unique())
            wrong_carbon_types = [i for i in all_carbon_types if i not in ['Fossil', 'Biogenic', 'Both']]
            if len(wrong_carbon_types) > 0:
                raise ValueError(f'The "Type" column of the carbon_content dataframe can only contain "Fossil", '
                                 f'"Biogenic", or "Both". The following types are not accepted: {wrong_carbon_types}')

        # Adding the Location column if it is missing
        if 'Location' not in self.mapping.columns:
            self.change_location_mapping_file()

        # Adding current code to the mapping file
        self.mapping['Current_code'] = self.mapping.apply(lambda row: self.main_database.get_code(
            product=row['Product'],
            activity=row['Activity'],
            location=row['Location'],
            database=row['Database']
        ), axis=1)

        # Creating a new code for each activity to be added
        self.mapping['New_code'] = self.mapping.apply(lambda row: random_code(), axis=1)

        N = self.mapping.shape[1]

        self.logger.info("Starting to remove double-counted flows")
        t1_dc = time.time()

        # Construction datasets
        if 'Construction' not in self.remove_double_counting_to:
            self._add_activities_to_database(act_type='Construction')
        else:
            mapping_constr = self.mapping_constr
            if self.esm_end_use_demands is None and self.extract_eol_from_construction is False:
                raise ValueError('Please provide a list of end-use demand categories for the ESM if you want to '
                                 'perform double-counting removal on construction datasets.')
            for cat in self.esm_end_use_demands:
                mapping_constr[cat] = -1
            if self.extract_eol_from_construction:
                mapping_constr['DECOMMISSION'] = -1
            (
                flows_set_to_zero_constr,
                ei_removal_constr,
                activities_subject_to_double_counting_constr
            ) = self._double_counting_removal(df=mapping_constr, N=N, ESM_inputs='all', ds_type='Construction')

        # Decommission datasets
        if 'Decommission' not in self.remove_double_counting_to:
            self._add_activities_to_database(act_type='Decommission')
        else:
            mapping_decom = self.mapping_decom
            if self.esm_end_use_demands is None:
                raise ValueError('Please provide a list of end-use demand categories for the ESM if you want to '
                                 'perform double-counting removal on decommission datasets.')
            for cat in self.esm_end_use_demands:
                mapping_decom[cat] = -1
            (
                flows_set_to_zero_decom,
                ei_removal_decom,
                activities_subject_to_double_counting_decom
            ) = self._double_counting_removal(df=mapping_decom, N=N, ESM_inputs='all', ds_type='Decommission')

        # Resource datasets
        if 'Resource' not in self.remove_double_counting_to:
            self._add_activities_to_database(act_type='Resource')
        else:
            mapping_res = self.mapping_res
            if self.esm_end_use_demands is None:
                raise ValueError('Please provide a list of end-use demand categories for the ESM if you want to '
                                 'perform double-counting removal on resource datasets.')
            for cat in self.esm_end_use_demands:
                mapping_res[cat] = -1
            (
                flows_set_to_zero_res,
                ei_removal_res,
                activities_subject_to_double_counting_res
            ) = self._double_counting_removal(df=mapping_res, N=N, ESM_inputs='all', ds_type='Resource')

        # Operation datasets (double-counting always applies)
        mapping_op = self.mapping_op
        (
            flows_set_to_zero,
            ei_removal,
            activities_subject_to_double_counting
        ) = self._double_counting_removal(df=mapping_op, N=N, ESM_inputs='all')
        t2_dc = time.time()
        self.logger.info(f"Double-counting removal done in {round(t2_dc - t1_dc, 1)} seconds")

        if len(self.products_without_a_cpc_category) > 0:
            self.logger.error(
                f'Some products in your foreground inventory do not have a CPC category, please map them in a '
                f'mapping_new_products_to_CPC dataframe, and give the latter as an argument of the add_CPC_categories '
                f'method of the Database class. Here is the list of products without a CPC category: '
                f'{self.products_without_a_cpc_category}'
            )

        if 'Construction' in self.remove_double_counting_to:
            flows_set_to_zero += flows_set_to_zero_constr
            activities_subject_to_double_counting += activities_subject_to_double_counting_constr

        if 'Decommission' in self.remove_double_counting_to:
            flows_set_to_zero += flows_set_to_zero_decom
            activities_subject_to_double_counting += activities_subject_to_double_counting_decom

        if 'Resource' in self.remove_double_counting_to:
            flows_set_to_zero += flows_set_to_zero_res
            activities_subject_to_double_counting += activities_subject_to_double_counting_res

        df_flows_set_to_zero = pd.DataFrame(
            data=flows_set_to_zero,
            columns=[
                'Name', 'Type', 'Product', 'Activity', 'Location', 'Database', 'Code',
                'Amount', 'Amount (scaled to the FU)',
                'Unit', 'Removed flow product', 'Removed flow activity',
                'Removed flow location', 'Removed flow database',
                'Removed flow code'
            ])
        df_flows_set_to_zero.drop_duplicates(inplace=True)

        ei_removal_amount = {}
        ei_removal_count = {}
        for tech in list(mapping_op.Name):
            ei_removal_amount[tech] = {}
            ei_removal_count[tech] = {}
            ei_removal_amount[tech]['Operation'] = {}
            ei_removal_count[tech]['Operation'] = {}
            for res in list(mapping_op.iloc[:, N:].columns):
                ei_removal_amount[tech]['Operation'][res] = {}
                ei_removal_count[tech]['Operation'][res] = {}
                for unit in ei_removal[tech][res]['amount'].keys():
                    ei_removal_amount[tech]['Operation'][res][unit] = ei_removal[tech][res]['amount'][unit]
                    ei_removal_count[tech]['Operation'][res][unit] = ei_removal[tech][res]['count'][unit]

        if 'Construction' in self.remove_double_counting_to:
            for tech in list(mapping_constr.Name):
                if tech not in ei_removal_amount.keys():
                    ei_removal_amount[tech] = {}
                    ei_removal_count[tech] = {}
                ei_removal_amount[tech]['Construction'] = {}
                ei_removal_count[tech]['Construction'] = {}
                for res in list(mapping_constr.iloc[:, N:].columns):
                    ei_removal_amount[tech]['Construction'][res] = {}
                    ei_removal_count[tech]['Construction'][res] = {}
                    for unit in ei_removal_constr[tech][res]['amount'].keys():
                        ei_removal_amount[tech]['Construction'][res][unit] = ei_removal_constr[tech][res]['amount'][unit]
                        ei_removal_count[tech]['Construction'][res][unit] = ei_removal_constr[tech][res]['count'][unit]

        if 'Decommission' in self.remove_double_counting_to:
            for tech in list(mapping_decom.Name):
                if tech not in ei_removal_amount.keys():
                    ei_removal_amount[tech] = {}
                    ei_removal_count[tech] = {}
                ei_removal_amount[tech]['Decommission'] = {}
                ei_removal_count[tech]['Decommission'] = {}
                for res in list(mapping_decom.iloc[:, N:].columns):
                    ei_removal_amount[tech]['Decommission'][res] = {}
                    ei_removal_count[tech]['Decommission'][res] = {}
                    for unit in ei_removal_decom[tech][res]['amount'].keys():
                        ei_removal_amount[tech]['Decommission'][res][unit] = ei_removal_decom[tech][res]['amount'][unit]
                        ei_removal_count[tech]['Decommission'][res][unit] = ei_removal_decom[tech][res]['count'][unit]

        if 'Resource' in self.remove_double_counting_to:
            for tech in list(mapping_res.Name):
                if tech not in ei_removal_amount.keys():
                    ei_removal_amount[tech] = {}
                    ei_removal_count[tech] = {}
                ei_removal_amount[tech]['Resource'] = {}
                ei_removal_count[tech]['Resource'] = {}
                for res in list(mapping_res.iloc[:, N:].columns):
                    ei_removal_amount[tech]['Resource'][res] = {}
                    ei_removal_count[tech]['Resource'][res] = {}
                    for unit in ei_removal_res[tech][res]['amount'].keys():
                        ei_removal_amount[tech]['Resource'][res][unit] = ei_removal_res[tech][res]['amount'][unit]
                        ei_removal_count[tech]['Resource'][res][unit] = ei_removal_res[tech][res]['count'][unit]

        records_amount = []
        for tech, v1 in ei_removal_amount.items():
            for phase, v2 in v1.items():
                for res, v3 in v2.items():
                    for unit, v4 in v3.items():
                        records_amount.append({
                            'Name': tech,
                            'Type': phase,
                            'Flow': res,
                            'Unit': unit,
                            'Amount': v4,
                        })
        double_counting_removal_amount = pd.DataFrame(records_amount)

        records_count = []
        for tech, v1 in ei_removal_count.items():
            for phase, v2 in v1.items():
                for res, v3 in v2.items():
                    for unit, v4 in v3.items():
                        records_count.append({
                            'Name': tech,
                            'Type': phase,
                            'Flow': res,
                            'Unit': unit,
                            'Count': v4,
                        })
        double_counting_removal_count = pd.DataFrame(records_count)

        double_counting_removal_amount = double_counting_removal_amount.merge(
            double_counting_removal_count,
            on=['Name', 'Type', 'Flow', 'Unit'],
            how='left',
        )

        df_activities_subject_to_double_counting = pd.DataFrame(
            data=activities_subject_to_double_counting,
            columns=['Name', 'Type', 'Activity name', 'Activity code', 'Amount']
        )

        self.double_counting_removal_amount = double_counting_removal_amount
        self.df_flows_set_to_zero = df_flows_set_to_zero
        self.df_activities_subject_to_double_counting = df_activities_subject_to_double_counting

        succeeded_dc = double_counting_removal_amount[
            double_counting_removal_amount['Type'] == 'Operation'
        ][['Name', 'Flow']].values.tolist()

        no_construction_list = self.no_construction_list
        missing_construction_flow = [i for i in df_activities_subject_to_double_counting.Name.unique() if (
                [i, 'CONSTRUCTION'] not in succeeded_dc
                and [i, 'OWN_CONSTRUCTION'] not in succeeded_dc
                and i not in no_construction_list
        )]

        if len(missing_construction_flow) > 0:
            self.logger.warning(
                f"No construction input flow was found in the following operation datasets (this is not necessarily "
                f"an issue, but you might want to have a look): {missing_construction_flow}")

        missing_input_flow = [i for i in self.model[self.model.Amount < 0][['Name', 'Flow']].values.tolist() if (
                (i not in succeeded_dc)
                & (i[0] in df_activities_subject_to_double_counting.Name.unique())
                & ([i[0], 'TRANSPORT_FUEL'] not in succeeded_dc)
                & ([i[0], 'PROCESS_FUEL'] not in succeeded_dc)
        )]
        missing_input_flow_dict = {}
        for key, value in missing_input_flow:
            missing_input_flow_dict.setdefault(key, []).append(value)

        self.missing_construction_flow = missing_construction_flow
        self.missing_input_flow_dict = missing_input_flow_dict

        if len(missing_input_flow) > 0:
            self.logger.warning(
                f"Some input flows could not be found in the following operation datasets (this might be due to the "
                f"operation dataset being a proxy of the technology or to an unmapped CPC category): "
                f"{missing_input_flow_dict}")

        for tec in missing_construction_flow:
            if tec in missing_input_flow_dict:
                missing_input_flow_dict[tec] += ['CONSTRUCTION']
            else:
                missing_input_flow_dict[tec] = ['CONSTRUCTION']

        missing_input_flow_df = pd.DataFrame(
            data=[missing_input_flow_dict.keys(), missing_input_flow_dict.values()]
        ).T.rename({0: 'Name', 1: 'Missing input flows'}, axis=1)

        if self.extract_eol_from_construction:
            self._add_decommission_datasets()

        if self.efficiency is not None:
            self.logger.info("Starting to correct efficiency differences")
            t1_eff = time.time()
            self._correct_esm_and_lca_efficiency_differences()
            t2_eff = time.time()
            self.logger.info(f"Efficiency differences corrected in {round(t2_eff - t1_eff, 1)} seconds")

        if self.carbon_content is not None:
            self.logger.info("Starting to solve the carbon balance")
            t1_cb = time.time()
            self._solve_carbon_balance(co2_flows=self.co2_flows)
            t2_cb = time.time()
            self.logger.info(f"Carbon balance solved in {round(t2_cb - t1_cb, 1)} seconds")

        if write_double_counting_removal_reports:
            Path(self.results_path_file).mkdir(parents=True, exist_ok=True)  # Create the folder if it does not exist
            double_counting_removal_amount.to_csv(f"{self.results_path_file}double_counting_removal.csv", index=False)
            df_flows_set_to_zero.to_csv(f"{self.results_path_file}removed_flows_list.csv", index=False)
            df_activities_subject_to_double_counting.to_csv(f"{self.results_path_file}activities_subject_to_double_counting.csv", index=False)
            missing_input_flow_df.to_csv(f"{self.results_path_file}missing_input_flows.csv", index=False)
            self.validation_double_counting(save_validation_report=True, return_validation_report=False)

        if write_database:
            self.logger.info("Starting to write database")
            t1_mod_inv = time.time()

            self.esm_db = Database(
                db_as_list=[act for act in self.main_database.db_as_list if act['database'] == self.esm_db_name])
            self.esm_db.write_to_brightway(self.esm_db_name)

            # Modify the written database according to the tech_specifics.csv file
            self._modify_written_activities(db=self.esm_db)

            t2_mod_inv = time.time()
            self.logger.info(f"Database written in {round(t2_mod_inv - t1_mod_inv, 1)} seconds")

        if return_database:
            if write_database:
                self.esm_db = Database(db_names=self.esm_db_name)  # accounts for modifications from tech_specifics.csv file
            else:
                self.esm_db = Database(
                    db_as_list=[act for act in self.main_database.db_as_list if act['database'] == self.esm_db_name])

            self.main_database = self.main_database - self.esm_db  # Remove ESM database from the main database
            return self.esm_db

        self.main_database = self.main_database - Database(
            db_as_list=[act for act in self.main_database.db_as_list if act['database'] == self.esm_db_name])

    def _add_technology_specifics(
            self,
            mapping_op: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add technology-specific inputs to the model file

        :param mapping_op: operation activities, mapping file merged with the model file
        :return: the updated mapping file
        """

        df_tech_specifics = self.tech_specifics

        # Add a construction input to technologies that have a construction phase
        mapping_op['OWN_CONSTRUCTION'] = (mapping_op['Name'].isin(self.no_construction_list)).astype(int) - 1

        # Add a decommission input to technologies that have a decommissioning phase outside their construction phase
        mapping_op['OWN_DECOMMISSION'] = (mapping_op['Name'].isin(self.no_decommission_list)).astype(int) - 1

        # Add a fuel input to mobility technologies (due to possible mismatch)
        mobility_list = list(df_tech_specifics[df_tech_specifics.Specifics == 'Mobility'].Name)
        mapping_op['TRANSPORT_FUEL'] = mapping_op.apply(lambda row: is_transport(row, mobility_list), axis=1)

        # Add a fuel input to process activities that could have a mismatch
        process_list = list(df_tech_specifics[df_tech_specifics.Specifics == 'Process'].Name)
        mapping_op['PROCESS_FUEL'] = (~mapping_op['Name'].isin(process_list)).astype(int) - 1

        return mapping_op

    def _add_activities_to_database(
            self,
            act_type: str,
    ) -> None:
        """
        Add new activities to the main database

        :param act_type: the type of activity, it can be 'Construction', 'Decommission', 'Operation', or 'Resource'
        :return: None
        """

        mapping_type = self.mapping[self.mapping['Type'] == act_type]
        db_as_list = self.main_database.db_as_list
        db_as_dict_code = self.main_database.db_as_dict_code

        for row in mapping_type.itertuples(index=False):
            ds = self._create_new_activity(
                name=row.Name,
                act_type=act_type,
                current_code=row.Current_code,
                new_code=row.New_code,
                database_name=row.Database,
                db_as_dict_code=db_as_dict_code,
            )
            db_as_list.append(ds)
        self.main_database.db_as_list = db_as_list

    def _create_new_activity(
            self,
            name: str,
            act_type: str,
            current_code: str,
            new_code: str,
            database_name: str,
            db_as_dict_code: dict,
    ) -> dict:
        """
        Create a new LCI dataset for the ESM technology or resource

        :param name: name of the technology or resource in the ESM
        :param act_type: the type of activity, it can be 'Construction', 'Decommission', 'Operation', or 'Resource'
        :param current_code: code of the activity in the original LCI database
        :param new_code: code of the new activity in the new LCI database
        :param database_name: name of the original LCI database
        :param db_as_dict_code: dictionary of the original LCI database with (database, code) as key
        :return: the new LCI dataset for the technology or resource
        """

        act = db_as_dict_code[(database_name, current_code)]

        new_act = copy.deepcopy(act)
        new_act['name'] = f'{name}, {act_type}'
        new_act['code'] = new_code
        new_act['database'] = self.esm_db_name
        prod_flow = Dataset(new_act).get_production_flow()
        prod_flow['name'] = f'{name}, {act_type}'
        prod_flow['code'] = new_code
        prod_flow['database'] = self.esm_db_name

        if act_type in self.regionalize_foregrounds:
            new_act = self._regionalize_activity_foreground(act=new_act)
        else:
            new_act['comment'] = f'This LCI dataset is a copy from {new_act["location"]}. ' + new_act.get('comment', '')

        return new_act

    def _modify_written_activities(
            self,
            db: Database,
            db_type: str = 'esm',
    ) -> None:
        """
        Modify the written database according to the tech_specifics.csv file and using functions from
        modify_inventory.py

        :param db: LCI database
        :param db_type: type of LCI database can be 'esm', 'esm results' or 'main'
        :return: None (activities are modified in the brightway project)
        """
        biosphere_db_name = self.biosphere_db_name

        if db_type == 'esm':
            db_name = self.esm_db_name
            return_type = 'name'
        elif db_type == 'esm results':
            db_name = self.esm_results_db_name
            return_type = 'code'
        elif db_type == 'main':
            db_name = db.db_names
            return_type = 'code'
        else:
            raise ValueError('db_type must be either "esm", "esm results" or "main"')

        # Change carbon flow of DAC from biogenic to fossil
        dac_technologies = list(self.tech_specifics[self.tech_specifics.Specifics == 'DAC'].Name)
        for tech in dac_technologies:
            activity_name_or_code = self._get_activity_name_or_code(tech=tech, return_type=return_type)
            if activity_name_or_code in [act[return_type] for act in db.db_as_list]:
                if return_type == 'name':
                    change_dac_biogenic_carbon_flow(
                        db_name=db_name,
                        activity_name=activity_name_or_code,
                        biosphere_db_name=biosphere_db_name,
                    )
                elif return_type == 'code':
                    change_dac_biogenic_carbon_flow(
                        db_name=db_name,
                        activity_code=activity_name_or_code,
                        biosphere_db_name=biosphere_db_name,
                    )
            else:
                self.logger.warning(f"Could not find activity {activity_name_or_code} in database {db_name} (modify "
                                    f"written activities - DAC).")

        # Change carbon flows of biofuel mobility technologies
        biofuel_mob_tech = self.tech_specifics[self.tech_specifics.Specifics == 'Biofuel'][
            ['Name', 'Amount']].values.tolist()
        for tech, biogenic_ratio in biofuel_mob_tech:
            activity_name_or_code = self._get_activity_name_or_code(tech=tech, return_type=return_type)
            if activity_name_or_code in [act[return_type] for act in db.db_as_list]:
                if return_type == 'name':
                    change_fossil_carbon_flows_of_biofuels(
                        db_name=db_name,
                        activity_name=activity_name_or_code,
                        biogenic_ratio=float(biogenic_ratio),
                        biosphere_db_name=biosphere_db_name,
                    )
                elif return_type == 'code':
                    change_fossil_carbon_flows_of_biofuels(
                        db_name=db_name,
                        activity_code=activity_name_or_code,
                        biogenic_ratio=float(biogenic_ratio),
                        biosphere_db_name=biosphere_db_name,
                    )
            else:
                self.logger.warning(f"Could not find activity {activity_name_or_code} in database {db_name} (modify "
                                    f"written activities - biofuel mobility technologies).")

        # Adjust carbon flows by a constant factor for some technologies
        carbon_flows_correction_tech = self.tech_specifics[self.tech_specifics.Specifics == 'Carbon flows'][
            ['Name', 'Amount']].values.tolist()
        for tech, factor in carbon_flows_correction_tech:
            activity_name_or_code = self._get_activity_name_or_code(tech=tech, return_type=return_type)
            if activity_name_or_code in [act[return_type] for act in db.db_as_list]:
                if return_type == 'name':
                    change_direct_carbon_emissions_by_factor(
                        db_name=db_name,
                        activity_name=activity_name_or_code,
                        factor=float(factor),
                    )
                elif return_type == 'code':
                    change_direct_carbon_emissions_by_factor(
                        db_name=db_name,
                        activity_code=activity_name_or_code,
                        factor=float(factor),
                    )
            else:
                self.logger.warning(f"Could not find activity {activity_name_or_code} in database {db_name} (modify "
                                    f"written activities - adjust direct carbon emissions).")

        # Add a CO2 flow to an activity
        add_fossil_carbon_flows_tech = self.tech_specifics[self.tech_specifics.Specifics.str.startswith('Add CO2')][
            ['Specifics', 'Name', 'Amount']].values.tolist()
        for spec, tech, amount in add_fossil_carbon_flows_tech:
            found_act = False
            co2_flow_type = re.search(r'\((.*?)\)', spec).group(1)
            for phase in ['Operation', 'Resource']:
                try:
                    activity_name_or_code = self._get_activity_name_or_code(tech=tech, return_type=return_type, phase=phase)
                except ValueError or IndexError:
                    continue
                if activity_name_or_code in [act[return_type] for act in db.db_as_list]:
                    found_act = True
                    if return_type == 'name':
                        add_carbon_dioxide_flow(
                            db_name=db_name,
                            activity_name=activity_name_or_code,
                            amount=float(amount),
                            biosphere_db_name=biosphere_db_name,
                            co2_flow_type=co2_flow_type,
                        )
                    elif return_type == 'code':
                        add_carbon_dioxide_flow(
                            db_name=db_name,
                            activity_code=activity_name_or_code,
                            amount=float(amount),
                            biosphere_db_name=biosphere_db_name,
                            co2_flow_type=co2_flow_type,
                        )
            if not found_act:
                self.logger.warning(f"Could not find activity {activity_name_or_code} in database {db_name} (modify "
                                    f"written activities - add CO2 flow).")

        # Add carbon capture to plant
        add_carbon_capture_tech = self.tech_specifics[self.tech_specifics.Specifics == 'Add CC'][
            ['Name', 'Amount']].values.tolist()
        for tech, type_and_ratio in add_carbon_capture_tech:
            activity_name_or_code = self._get_activity_name_or_code(tech=tech, return_type=return_type)
            if activity_name_or_code in [act[return_type] for act in db.db_as_list]:
                if return_type == 'name':
                    type_and_ratio = type_and_ratio.split(', ')
                    add_carbon_capture_to_plant(
                        activity_database_name=db_name,
                        premise_database_name=self.main_database_name,
                        activity_name=activity_name_or_code,
                        plant_type=str(type_and_ratio[0]),
                        capture_ratio=float(type_and_ratio[1]),
                    )
                elif return_type == 'code':
                    type_and_ratio = type_and_ratio.split(', ')
                    add_carbon_capture_to_plant(
                        activity_database_name=db_name,
                        premise_database_name=self.main_database_name,
                        activity_code=activity_name_or_code,
                        plant_type=str(type_and_ratio[0]),
                        capture_ratio=float(type_and_ratio[1]),
                    )
            else:
                self.logger.warning(f"Could not find activity {activity_name_or_code} in database {db_name} (modify "
                                    f"written activities - add carbon capture flow).")

        # Change the amount of a flow in a dataset
        change_flow_amount_tech = self.tech_specifics[self.tech_specifics.Specifics.str.startswith('Change flow amount')][
            ['Specifics', 'Name', 'Amount']].values.tolist()
        for spec, tech, type_code_and_new_amount in change_flow_amount_tech:
            ds_type = re.search(r'\((.*?)\)', spec).group(1)
            activity_name_or_code = self._get_activity_name_or_code(tech=tech, return_type=return_type, phase=ds_type)
            if activity_name_or_code in [act[return_type] for act in db.db_as_list]:
                if return_type == 'name':
                    type_code_and_new_amount = type_code_and_new_amount.split('; ')
                    change_flow_amount(
                        db_name=db_name,
                        activity_name=activity_name_or_code,
                        flow_type=str(type_code_and_new_amount[0]),
                        flow_code_or_name=str(type_code_and_new_amount[1]),
                        new_value=float(type_code_and_new_amount[2]),
                    )
                elif return_type == 'code':
                    type_code_and_new_amount = type_code_and_new_amount.split('; ')
                    change_flow_amount(
                        db_name=db_name,
                        activity_code=activity_name_or_code,
                        flow_type=str(type_code_and_new_amount[0]),
                        flow_code_or_name=str(type_code_and_new_amount[1]),
                        new_value=float(type_code_and_new_amount[2]),
                    )
            else:
                self.logger.warning(f"Could not find activity {activity_name_or_code} in database {db_name} (modify "
                                    f"written activities - change flow amount).")

    def _get_activity_name_or_code(
            self,
            tech: str,
            return_type: str,
            phase: str = 'Operation',
    ) -> str:
        """
        Returns the name of code of the activity

        :param tech: name of the ESM technology
        :param return_type: type of return, can be 'name' or 'code'
        :param phase: phase of the technology, can be 'Operation', 'Construction', 'Decommission' or 'Resource'
        :return: name or code
        """
        if return_type == 'name':
            return f'{tech}, {phase}'
        elif return_type == 'code':
            try:
                new_code = self.mapping[(self.mapping.Name == tech) & (self.mapping.Type == phase)].New_code.iloc[0]
                return new_code
            except IndexError:
                raise ValueError(f"The new code of {tech} ({phase}) could not be found in the mapping file.")
        else:
            raise ValueError(f"return_type should be 'name' or 'code', {return_type} is not supported.")

    def _get_original_code(self) -> None:
        """
        Creates the Current_code column in the mapping DataFrame, which contains the original code from the main database.

        :return: None (updates the mapping DataFrame)
        """
        main_db_as_dict_name = self.main_database.db_as_dict_name
        self.mapping['Current_code'] = self.mapping.apply(lambda x: main_db_as_dict_name[(
            x['Activity'],
            x['Product'],
            x['Location'],
            x['Database'],
        )]['code'], axis=1)

    def _get_new_code(self) -> None:
        """
        Creates the New_code column in the mapping DataFrame, which contains the new code from the ESM database.

        :return: None (updates the mapping DataFrame)
        """
        esm_db_name = self.esm_db_name
        if self.esm_db is None:
            self.esm_db = Database(esm_db_name)
        esm_db = self.esm_db
        esm_db_as_dict_name = esm_db.db_as_dict_name
        if self.operation_metrics_for_all_time_steps:
            self.mapping['New_code'] = self.mapping.apply(
                lambda x: self._get_new_code_previous_years(x, esm_db_as_dict_name)
                if x['Type'] in ['Construction', 'Decommission', 'Operation', 'Resource'] else None, axis=1)
        else:
            self.mapping['New_code'] = self.mapping.apply(
                lambda x: self._get_new_code_iteration(x, esm_db_as_dict_name)
                if x['Type'] in ['Construction', 'Decommission', 'Operation', 'Resource'] else None, axis=1)

    def _get_new_code_iteration(self, row: pd.Series, esm_db_as_dict_name: dict) -> str:
        """
        Function to iterate over the rows of the mapping DataFrame and get the new code for each activity.

        :param row: row of the mapping DataFrame
        :param esm_db_as_dict_name: dictionary of the ESM database with (name, product, location, database) as key
        :return: code of the activity in the ESM database
        """
        if row['Type'] in self.regionalize_foregrounds:
            try:
                return esm_db_as_dict_name[(
                    f"{row['Name']}, {row['Type']}",
                    row['Product'],
                    self.esm_location,
                    self.esm_db_name,
                )]['code']
            except KeyError:
                return esm_db_as_dict_name[(
                    f"{row['Name']}, {row['Type']}",
                    row['Product'],
                    row['Location'],
                    self.esm_db_name,
                )]['code']
        else:
            return self.esm_db.db_as_dict_name[(
                f"{row['Name']}, {row['Type']}",
                row['Product'],
                row['Location'] if not self.multi_regional else self.esm_location,
                self.esm_db_name,
            )]['code']

    def _get_new_code_previous_years(self, row: pd.Series, esm_db_as_dict_name: dict) -> str:
        """
        Function to iterate over the rows of the mapping DataFrame and get the new code for each activity,
        considering the year of the activity. This is used when operation metrics for all time steps are required.

        :param row: row of the mapping DataFrame
        :param esm_db_as_dict_name: dictionary of the ESM database with (name, product, location, database) as key
        :return: code of the activity in the ESM database
        """
        if row['Type'] in self.regionalize_foregrounds:
            try:
                if row['Year'] == self.year:
                    return esm_db_as_dict_name[(
                        f"{row['Name']}, {row['Type']}",
                        row['Product'],
                        self.esm_location,
                        self.esm_db_name,
                    )]['code']
                elif row['Year'] < self.year:
                    return esm_db_as_dict_name[(
                        f"{row['Name']}, {row['Type']} ({row['Year']})",
                        row['Product'],
                        self.esm_location,
                        self.esm_db_name,
                    )]['code']
                else:
                    raise ValueError(f"Year of the following row is greater than the current year {self.year}: {row}")
            except KeyError:
                if row['Year'] == self.year:
                    return esm_db_as_dict_name[(
                        f"{row['Name']}, {row['Type']}",
                        row['Product'],
                        row['Location'],
                        self.esm_db_name,
                    )]['code']
                elif row['Year'] < self.year:
                    return esm_db_as_dict_name[(
                        f"{row['Name']}, {row['Type']} ({row['Year']})",
                        row['Product'],
                        row['Location'],
                        self.esm_db_name,
                    )]['code']
                else:
                    raise ValueError(f"Year of the following row is greater than the current year {self.year}: {row}")
        else:
            location = row['Location'] if not self.multi_regional else self.esm_location
            if row['Year'] == self.year:
                return esm_db_as_dict_name[(
                    f"{row['Name']}, {row['Type']}",
                    row['Product'],
                    location,
                    self.esm_db_name,
                )]['code']
            elif row['Year'] < self.year:
                return esm_db_as_dict_name[(
                    f"{row['Name']}, {row['Type']} ({row['Year']})",
                    row['Product'],
                    location,
                    self.esm_db_name,
                )]['code']
            else:
                raise ValueError(f"Year of the following row is greater than the current year {self.year}: {row}")


def is_transport(row: pd.Series, mobility_list: list[str]) -> int:
    """
    Add a fuel input to mobility technologies (due to possible mismatch)

    :param row: row of the model file
    :param mobility_list: list of mobility technologies
    :return: -1 if mobility technology, 0 otherwise
    """
    if len(row[row == 1]) == 0:
        return 0
    elif row[row == 1].index[0] in mobility_list:
        return -1
    else:
        return 0


class MultiRegionalESM(ESM):
    """
    The MultiRegionalESM class inherits from the ESM class and is used to create the ESM databases, impact score
    dataframes, .dat files, etc. corresponding to the different regions of a multi-regional ESM.
    """

    def __init__(
            self,
            esm_locations: list[str] = None,
            accepted_locations: dict[str, list[str]] = None,
            locations_ranking: dict[str, list[str]] = None,
            *args, **kwargs
    ):
        super().__init__(
            esm_location=esm_locations[0],
            accepted_locations=accepted_locations[esm_locations[0]] if accepted_locations is not None else [esm_locations[0]],
            locations_ranking=locations_ranking[esm_locations[0]] if locations_ranking is not None else [esm_locations[0], 'RoW', 'GLO'],
            *args,
            **kwargs,
        )

        self.esm_locations = esm_locations
        self.accepted_locations = accepted_locations if accepted_locations is not None else {esm_loc: [esm_loc] for esm_loc in esm_locations}
        self.locations_ranking = locations_ranking if accepted_locations is not None else {esm_loc: [esm_loc, 'RoW', 'GLO'] for esm_loc in esm_locations}
        self.multi_regional = True

    def change_location_mapping_file(self):
        accepted_locations_all_regions = self.accepted_locations
        locations_ranking_all_regions = self.locations_ranking
        list_mapping_all_regions = []
        for region in self.esm_locations:
            self.esm_location = region
            self.accepted_locations = accepted_locations_all_regions[region]
            self.locations_ranking = locations_ranking_all_regions[region]
            self.best_loc_in_ranking = {}
            super().change_location_mapping_file()
            mapping_copy = self.mapping.copy()
            mapping_copy['Region'] = region
            list_mapping_all_regions.append(mapping_copy)

        self.mapping = pd.concat(list_mapping_all_regions)
        self.accepted_locations = accepted_locations_all_regions
        self.locations_ranking = locations_ranking_all_regions

    def create_esm_database(
            self,
            return_database: bool = False,
            write_database: bool = True,
            *args, **kwargs
    ) -> Database | None:

        if write_database is False and len(self.tech_specifics) > 0:
            self.logger.warning('Some of the changes from tech_specifics.csv will not be applied as the ESM database '
                                'will not be written to brightway (write_database is False).')

        all_esm_databases = Database(db_as_list=[])

        # Store the original ESM variable values
        original_results_path_file = self.results_path_file
        accepted_locations_all_regions = self.accepted_locations
        locations_ranking_all_regions = self.locations_ranking
        if 'Location' not in self.mapping.columns or 'Region' not in self.mapping.columns:
            self.change_location_mapping_file()
        mapping_all_regions = self.mapping

        for region in self.esm_locations:  # Iterate over all regions

            # Update the ESM variable values for the current region
            self.results_path_file = f'{original_results_path_file}{region}/'
            self.esm_location = region
            self.accepted_locations = accepted_locations_all_regions[region]
            self.locations_ranking = locations_ranking_all_regions[region]
            self.best_loc_in_ranking = {}
            self.mapping = mapping_all_regions[mapping_all_regions['Region'] == region]

            self.logger.info(f"Creating datasets for region {region}" + (f" in {self.year}" if self.year is not None else ""))
            # create the ESM database for the current region
            esm_db = super().create_esm_database(
                return_database=True,
                write_database=False,
                *args, **kwargs
            )

            # Change the dataset locations to the current region
            mapping = self.mapping
            for act in esm_db.db_as_list:
                if (
                        (act['name'].split(', ')[0] in list(mapping['Name'].unique()))
                        & (act['name'].split(', ')[1] in ['Operation', 'Construction', 'Decommission', 'Resource'])
                ):  # if act is an ESM technology/resource
                    prod_flow = Dataset(act).get_production_flow()
                    act['location'] = region
                    prod_flow['location'] = region
                    act['comment'] = f'ESM region: {region}. ' + act.get('comment', '')

            all_esm_databases += esm_db  # concatenate all ESM databases created for each region

        # Restore the original ESM variable values
        self.results_path_file = original_results_path_file
        self.accepted_locations = accepted_locations_all_regions
        self.locations_ranking = locations_ranking_all_regions
        self.mapping = mapping_all_regions

        if write_database:
            self.logger.info("Starting to write database")
            t1_mod_inv = time.time()

            all_esm_databases.write_to_brightway(self.esm_db_name)

            # Modify the written database according to the tech_specifics.csv file
            self._modify_written_activities(db=all_esm_databases)

            t2_mod_inv = time.time()
            self.logger.info(f"Database written in {round(t2_mod_inv - t1_mod_inv, 1)} seconds")

        if return_database:
            if write_database:
                all_esm_databases = Database(db_names=self.esm_db_name)  # accounts for modifications from tech_specifics.csv file

            return all_esm_databases

    def _get_new_code(self) -> None:

        mapping_all_regions = self.mapping
        list_mapping_all_regions = []

        for region in self.esm_locations:  # Iterate over all regions

            # Update the ESM variable values for the current region
            self.esm_location = region
            self.mapping = mapping_all_regions[mapping_all_regions['Region'] == region]

            super()._get_new_code()
            list_mapping_all_regions.append(self.mapping)

        self.mapping = pd.concat(list_mapping_all_regions)

    def compute_impact_scores(self, assessment_type: str = 'esm', *args, **kwargs):

        if 'Location' not in self.mapping.columns or 'Region' not in self.mapping.columns:
            self.change_location_mapping_file()

        if 'Region' not in self.technology_compositions.columns:
            self.technology_compositions = self.technology_compositions.merge(pd.DataFrame({'Region': self.esm_locations}), how='cross')

        list_df_activities_subject_to_double_counting = []
        for region in self.esm_locations:
            df = pd.read_csv(f"{self.results_path_file}{region}/activities_subject_to_double_counting.csv")
            df['Region'] = region
            list_df_activities_subject_to_double_counting.append(df)
        self.df_activities_subject_to_double_counting = pd.concat(list_df_activities_subject_to_double_counting)

        impact_scores, contrib_analysis, df_req_technosphere = super().compute_impact_scores(
            assessment_type=assessment_type,
            *args, **kwargs,
        )

        if assessment_type == 'esm':
            df_new_codes = pd.concat([
                self.mapping[['New_code', 'Region']],
                self.technology_compositions[['New_code', 'Region']],
            ])
        else:
            df_new_codes = self.mapping[['New_code', 'Region']]

        code_to_region_dict = dict(zip(df_new_codes['New_code'], df_new_codes['Region']))
        impact_scores['Region'] = impact_scores.apply(lambda x: code_to_region_dict[x['New_code']], axis=1)
        if contrib_analysis is not None:
            contrib_analysis['act_region'] = contrib_analysis.apply(lambda x: code_to_region_dict[x['act_code']], axis=1)
        if df_req_technosphere is not None:
            df_req_technosphere['Region'] = df_req_technosphere.apply(lambda x: code_to_region_dict[x['New_code']], axis=1)

        return impact_scores, contrib_analysis, df_req_technosphere

    def create_new_database_with_esm_results(
            self,
            esm_results: pd.DataFrame,
            return_database: bool = False,
            write_database: bool = True,
            *args, **kwargs
    ) -> Database | None:

        if return_database is False and write_database is False:
            raise ValueError('The new database should be either returned or written.')

        all_esm_results_databases = Database(db_as_list=[])

        # Store the original ESM variable values
        esm_results_db_name = self.esm_results_db_name
        original_results_path_file = self.results_path_file
        accepted_locations_all_regions = self.accepted_locations
        locations_ranking_all_regions = self.locations_ranking
        if 'Location' not in self.mapping.columns or 'Region' not in self.mapping.columns:
            self.change_location_mapping_file()
        if 'New_code' not in self.mapping.columns:
            self._get_new_code()
        if 'Current_code' not in self.mapping.columns:
            self._get_original_code()
        mapping_all_regions = self.mapping.copy()

        for region in self.esm_locations:  # Iterate over all regions

            # Update the ESM variable values for the current region
            self.results_path_file = f'{original_results_path_file}{region}/'
            self.esm_location = region
            self.accepted_locations = accepted_locations_all_regions[region]
            self.locations_ranking = locations_ranking_all_regions[region]
            self.best_loc_in_ranking = {}
            self.mapping = mapping_all_regions[mapping_all_regions['Region'] == region]

            # Those will be loaded in the methods
            self.efficiency_differences_report = None
            self.df_flows_set_to_zero = None
            self.double_counting_removal_amount = None

            # create the ESM database for the current region
            esm_results_db = super().create_new_database_with_esm_results(
                return_database=True,
                write_database=False,
                esm_results=esm_results[esm_results['Region'] == region],
                *args, **kwargs
            )

            # Change the dataset locations to the current region
            for act in esm_results_db.db_as_list:
                prod_flow = Dataset(act).get_production_flow()
                act['location'] = region
                prod_flow['location'] = region
                act['comment'] = f'ESM region: {region}. ' + act.get('comment', '')

            all_esm_results_databases += esm_results_db  # concatenate all databases created for each region

        # Restore the original ESM variable values
        self.results_path_file = original_results_path_file
        self.accepted_locations = accepted_locations_all_regions
        self.locations_ranking = locations_ranking_all_regions
        self.mapping = mapping_all_regions

        if write_database:
            all_esm_results_databases.write_to_brightway(esm_results_db_name)
            self.logger.info("Relinking the energy flows of the ESM results database to itself...")
            self.connect_esm_results_to_database(
                create_new_db=False,
                esm_results_db_name=esm_results_db_name,
                specific_db_name=esm_results_db_name,
            )

        if write_database:
            # Modifies the written database according to specifications in tech_specifics.csv
            self._modify_written_activities(db=all_esm_results_databases, db_type='esm results')
        else:
            self.logger.info('The techs_specifics.csv file has not been applied because the database has not been written.')

        if return_database:
            if write_database:
                all_esm_results_databases = Database(esm_results_db_name)  # accounts for modifications from tech_specifics.csv file

            return all_esm_results_databases

    def connect_esm_results_to_database(
            self,
            create_new_db: bool = False,
            write_database: bool = False,
            locations: dict[str, str] = None,
            new_db_name: str = None,
            *args, **kwargs
    ) -> None:

        for region in self.esm_locations:
            self.esm_location = region

            super().connect_esm_results_to_database(
                create_new_db=create_new_db,
                write_database=False,
                locations=locations[region] if locations is not None else [region],
                new_db_name=new_db_name,
                *args, ** kwargs
            )

        if new_db_name is None and create_new_db is True:
            new_db_name = self.main_database.db_names + f'_with_esm_results'

        if create_new_db and write_database:
            self.main_database.write_to_brightway(new_db_name)  # Write the new database


class PathwayESM(ESM):
    """
    The PathwayESM class inherits from the ESM class and is used to create the ESM databases, impact score
    dataframes, .dat files, etc. corresponding to all time steps of a pathway ESM.
    """

    def __init__(
            self,
            time_steps: list[dict],
            operation_metrics_for_all_time_steps: bool = False,
            *args, **kwargs
    ):
        """
        Initialize the PathwayESM class. See ESM.__init__ for full argument documentation.

        :param time_steps: List of dictionaries, each containing parameters for a time step in the pathway ESM.
            A time step should contain at least the 'year' and 'main_database' keys, and optionally
            'main_database_name', 'model' and 'lifetime'.
        :param operation_metrics_for_all_time_steps: if True, the operation metrics for technologies that were
            installed in previous time steps (i.e., with a different efficiency that the one of the current year)
            are added to each yearly database.
        """
        if 'model' in time_steps[0] and 'lifetime' in time_steps[0]:
            super().__init__(
                model=time_steps[0]['model'],
                lifetime=time_steps[0]['lifetime'],
                main_database=time_steps[0]['main_database'],
                *args,
                **kwargs,
            )
        elif 'lifetime' in time_steps[0]:
            super().__init__(
                lifetime=time_steps[0]['lifetime'],
                main_database=time_steps[0]['main_database'],
                *args,
                **kwargs,
            )
        elif 'model' in time_steps[0]:
            super().__init__(
                model=time_steps[0]['model'],
                main_database=time_steps[0]['main_database'],
                *args,
                **kwargs,
            )
        else:
            super().__init__(
                main_database=time_steps[0]['main_database'],
                *args,
                **kwargs,
            )

        self.time_steps = time_steps
        self.pathway = True
        self.year = None
        self.list_of_years = [time_step['year'] for time_step in self.time_steps]
        self.operation_metrics_for_all_time_steps = operation_metrics_for_all_time_steps

        self.time_steps = sorted(self.time_steps, key=lambda x: x['year'])  # Sort time steps by year

        list_mapping_time_steps = []

        mapping_copy = self.mapping.copy()
        mapping_copy['Year'] = self.time_steps[0]['year']
        list_mapping_time_steps.append(mapping_copy)

        for i in range(1, len(self.time_steps)):  # Iterate over all time steps but the first one

            self.mapping['Database'] = self.mapping['Database'].replace(
                self.time_steps[i-1]['main_database'].db_names,
                self.time_steps[i]['main_database'].db_names,
            )

            mapping_copy = self.mapping.copy()
            mapping_copy['Year'] = self.time_steps[i]['year']
            list_mapping_time_steps.append(mapping_copy)  # Store the mapping with new codes for each time step

        self.mapping = pd.concat(list_mapping_time_steps, ignore_index=True)  # Concatenate all mappings
        self.mapping.drop_duplicates(inplace=True)  # Remove duplicates for the current time step

        list_model_year = []
        list_lifetime_year = []
        for time_step in time_steps:
            if 'model' in time_step:
                model_year = time_step['model'].copy()
            else:
                model_year = self.model.copy()
            model_year['Year'] = time_step['year']
            list_model_year.append(model_year)

            if 'lifetime' in time_step:
                lifetime_year = time_step['lifetime'].copy()
            else:
                lifetime_year = self.model.copy()
            lifetime_year['Year'] = time_step['year']
            list_lifetime_year.append(lifetime_year)
        self.model_all_time_steps = pd.concat(list_model_year, ignore_index=True)
        self.lifetime_all_time_steps = pd.concat(list_lifetime_year, ignore_index=True)

    def change_location_mapping_file(self) -> None:

        list_mapping_time_steps = []
        mapping_all_time_steps = self.mapping.copy()

        for i in range(len(self.time_steps)):  # Iterate over all time steps
            time_step = self.time_steps[i]
            year = time_step['year']
            self.mapping = mapping_all_time_steps[mapping_all_time_steps['Year'] == year].copy()
            self.main_database = time_step['main_database']

            super().change_location_mapping_file()

            mapping_copy = self.mapping.copy()
            list_mapping_time_steps.append(mapping_copy)  # Store the mapping with new codes for each time step

        self.mapping = pd.concat(list_mapping_time_steps, ignore_index=True)  # Concatenate all mappings


    def create_esm_database(
            self,
            return_database: bool = False,
            write_database: bool = True,
            *args, **kwargs
    ) -> Database | None:

        all_esm_databases = Database(db_as_list=[])

        # Store the original ESM variable values
        original_esm_db_name = self.esm_db_name
        original_results_path_file = self.results_path_file
        mapping_all_time_steps = self.mapping.copy()

        self.year = self.time_steps[0]['year']
        self.esm_db_name += f'_{self.year}'
        self.results_path_file += f'{self.year}/'

        if self.operation_metrics_for_all_time_steps and len(self.time_steps) == 1:
            raise ValueError("You must have at least two time steps to set 'operation_metrics_for_all_time_steps' to True.")

        for i in range(len(self.time_steps)):  # Iterate over all time steps

            time_step = self.time_steps[i]

            # Update the ESM variable values for the current time step
            self.esm_db_name = self.esm_db_name.replace(str(self.year), str(time_step['year']))
            self.results_path_file = self.results_path_file.replace(str(self.year), str(time_step['year']))

            self.year = time_step['year']
            if 'model' in time_step:
                self.model = time_step['model']
            self.main_database = time_step['main_database']
            if 'main_database_name' in time_step:
                self.main_database_name = time_step['main_database_name']
            else:
                self.main_database_name = self.main_database.db_names
            self.mapping = mapping_all_time_steps[mapping_all_time_steps['Year'] == self.year].copy()

            # create the ESM database for the current time step
            if self.operation_metrics_for_all_time_steps:
                esm_db = super().create_esm_database(
                    return_database=True,
                    write_database=False,
                    *args, **kwargs
                )
                all_esm_databases += esm_db  # concatenate all ESM databases created for each time step

            elif return_database:
                esm_db = super().create_esm_database(
                    return_database=return_database,
                    write_database=write_database,
                    *args, **kwargs
                )
                all_esm_databases += esm_db  # concatenate all ESM databases created for each time step

            else:
                super().create_esm_database(
                    return_database=return_database,
                    write_database=write_database,
                    *args, **kwargs
                )

        # Restore the original ESM variable values
        self.esm_db_name = original_esm_db_name
        self.results_path_file = original_results_path_file
        self.mapping = mapping_all_time_steps

        # add operation metrics for all time steps if requested
        if self.operation_metrics_for_all_time_steps:
            all_esm_databases = self._add_operation_metrics_for_previous_time_steps(
                all_esm_databases=all_esm_databases,
                write_database=write_database,
            )

        if return_database:
            # returns the concatenation of all ESM databases created for each time step
            return all_esm_databases

    def _add_operation_metrics_for_previous_time_steps(
            self,
            all_esm_databases: Database,
            write_database: bool,
    ) -> Database:

        # Store the original ESM variable values
        original_esm_db_name = self.esm_db_name

        year = self.time_steps[0]['year']
        self.esm_db_name += f'_{year}'

        if write_database:
            # Load the completed ESM database for the current year
            esm_db_current_year = Database(
                db_as_list=[i for i in all_esm_databases.db_as_list if i['database'] == self.esm_db_name])

            # Write the ESM database for the current year to Brightway
            esm_db_current_year.write_to_brightway(self.esm_db_name)

        for i in range(1, len(self.time_steps)):  # Iterate over all time steps but the first one
            current_year = self.time_steps[i]['year']
            previous_year = self.time_steps[i-1]['year']
            main_database_current_year = self.time_steps[i]['main_database']
            main_database_name_current_year = main_database_current_year.db_names
            main_database_previous_year = self.time_steps[i-1]['main_database']
            main_database_name_previous_year = main_database_previous_year.db_names

            # Load the ESM database for the previous year (operation datasets only)
            esm_db_previous_year = Database(db_as_list=[
                i for i in copy.deepcopy(all_esm_databases.db_as_list) if
                (i['database'] == self.esm_db_name)
                & (', Construction' not in i['name'])  # Exclude construction activities
                & (', Decommission' not in i['name'])  # Exclude decommission activities
                & (', Resource' not in i['name'])  # Exclude resource activities
            ])

            # Rename datasets in the previous year ESM database
            for act in esm_db_previous_year.db_as_list:
                if act['name'].endswith(', Operation'):
                    act['name'] = act['name'].replace(', Operation', f', Operation ({previous_year})')

            # Update the ESM variable values for the current time step
            self.esm_db_name = self.esm_db_name.replace(str(previous_year), str(current_year))

            esm_db_previous_year.relink(
                name_database_unlink=main_database_name_previous_year,
                name_database_relink=main_database_name_current_year,
                database_relink_as_list=main_database_current_year.db_as_list,
                based_on='name',
            )

            # Change database name in the previous year ESM database
            for act in esm_db_previous_year.db_as_list:
                act['database'] = self.esm_db_name
                for exc in act['exchanges']:
                    if (
                            (', Construction' not in exc['name'])
                            & (exc['amount'] != 0)
                            & (exc['database'] == self.esm_db_name.replace(str(current_year), str(previous_year)))
                    ):
                        exc['database'] = self.esm_db_name
                        if 'input' in exc.keys():
                            exc['input'] = (self.esm_db_name, exc['input'][1])

            # Add the relinked previous year ESM database (operation datasets only) to the current year ESM database
            all_esm_databases += esm_db_previous_year

            # Load the completed ESM database for the current year
            esm_db_current_year = Database(db_as_list=[i for i in all_esm_databases.db_as_list if i['database'] == self.esm_db_name])

            if write_database:
                # Write the ESM database for the current year to Brightway
                esm_db_current_year.write_to_brightway(self.esm_db_name)

        # Restore the original ESM variable values
        self.esm_db_name = original_esm_db_name

        return all_esm_databases

    def _add_direct_emissions_of_previous_time_steps(
            self,
            list_df_time_steps: list[pd.DataFrame],
    ) -> list[pd.DataFrame]:
        """
        Add, to each time step, the direct emissions metrics of the technologies installed in previous time steps. They
        are the ones computed for the installation year, as direct emissions do not depend on the background.

        :param list_df_time_steps: list of direct emissions dataframes (one per time step, in chronological order) with
            the 'Year' and 'Year_inst' columns
        :return: list of dataframes including the direct emissions of technologies installed in previous time steps
        """
        list_df_all_time_steps = []

        for i, df in enumerate(list_df_time_steps):  # i is the time step of installation
            list_df_all_time_steps.append(df)
            for time_step in self.time_steps[i+1:]:  # time steps in which the technologies are still operating
                df_next_time_step = df.copy()
                df_next_time_step['Year'] = time_step['year']  # 'Year_inst' remains the installation year
                list_df_all_time_steps.append(df_next_time_step)

        return list_df_all_time_steps

    def compute_impact_scores(
            self,
            esm_db_name: str = None,
            *args, **kwargs
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:

        list_impact_scores_time_steps = []
        list_contrib_analysis_time_steps = []
        list_req_technosphere_time_steps = []

        if 'Current_code' not in self.mapping.columns:
            self.main_database = sum([i['main_database'] for i in self.time_steps])
            self._get_original_code()

        # Store the original ESM variable values
        original_esm_db_name = self.esm_db_name
        mapping_all_time_steps = self.mapping.copy()
        original_results_path_file = self.results_path_file

        self.year = self.time_steps[0]['year']
        if esm_db_name is not None:
            self.esm_db_name = esm_db_name
        else:
            self.esm_db_name += f'_{self.year}'
        self.results_path_file += f'{self.year}/'

        direct_emissions = kwargs.get('assessment_type', 'esm') == 'direct emissions'

        for i in range(len(self.time_steps)):

            time_step = self.time_steps[i]

            # Update the ESM variable values for the current time step
            self.esm_db_name = self.esm_db_name.replace(str(self.year), str(time_step['year']))
            self.esm_db = Database(db_names=self.esm_db_name)
            if 'lifetime' in time_step:
                self.lifetime = time_step['lifetime']
            self.results_path_file = self.results_path_file.replace(str(self.year), str(time_step['year']))
            if not self.multi_regional:  # in multi-regional ESMs, files are read for each region in MultiRegionalESM
                self.df_activities_subject_to_double_counting = pd.read_csv(f"{self.results_path_file}activities_subject_to_double_counting.csv")

            self.year = time_step['year']
            self.main_database = time_step['main_database']
            if 'main_database_name' in time_step:
                self.main_database_name = time_step['main_database_name']
            else:
                self.main_database_name = self.main_database.db_names

            if self.operation_metrics_for_all_time_steps and not direct_emissions:
                # for direct emissions, there is no need to include previous time steps: they are unchanged as they
                # only account for the foreground emissions
                self.mapping = mapping_all_time_steps[
                    (mapping_all_time_steps['Year'] == self.year)
                    | ((mapping_all_time_steps['Year'] < self.year) & (mapping_all_time_steps['Type'] == 'Operation'))
                ].copy()
            else:
                self.mapping = mapping_all_time_steps[mapping_all_time_steps['Year'] == self.year].copy()

            # Compute impact scores for the current time step
            impact_scores, contrib_analysis, df_req_technosphere = super().compute_impact_scores(*args, **kwargs)
            impact_scores['Year'] = self.year

            if self.operation_metrics_for_all_time_steps:
                impact_scores = impact_scores.merge(self.mapping[['New_code', 'Year']], on='New_code', how='left', suffixes=('', '_inst'))
                impact_scores['Year_inst'] = impact_scores['Year_inst'].fillna(self.year).astype(int)  # compositions are not in the mapping
                # impact_scores['Name'] = impact_scores.apply(
                #     lambda x: f'{x["Name"]} ({x["Year_inst"]})' if x["Year_inst"] < x["Year"] else x["Name"], axis=1)

            list_impact_scores_time_steps.append(impact_scores)

            if contrib_analysis is not None:
                contrib_analysis['Year'] = self.year

                if self.operation_metrics_for_all_time_steps:
                    contrib_analysis = contrib_analysis.merge(
                        self.mapping[['New_code', 'Year']],
                        left_on='act_code',
                        right_on='New_code',
                        suffixes=('', '_inst')
                    )
                    # contrib_analysis['act_name'] = contrib_analysis.apply(
                    #     lambda x: f'{x["act_name"]} ({x["Year_inst"]})' if x["Year_inst"] < x["Year"] else x["act_name"],
                    #     axis=1)

                list_contrib_analysis_time_steps.append(contrib_analysis)

            if df_req_technosphere is not None:
                df_req_technosphere['Year'] = self.year
                list_req_technosphere_time_steps.append(df_req_technosphere)

        if self.operation_metrics_for_all_time_steps and direct_emissions:
            # Direct emissions only depend on the foreground, which remains the same after installation: the direct
            # emissions of the technologies installed in previous time steps are the ones of their installation year
            list_impact_scores_time_steps = self._add_direct_emissions_of_previous_time_steps(list_impact_scores_time_steps)
            list_contrib_analysis_time_steps = self._add_direct_emissions_of_previous_time_steps(list_contrib_analysis_time_steps)

        impact_scores = pd.concat(list_impact_scores_time_steps, ignore_index=True)

        if len(list_contrib_analysis_time_steps) > 0:
            contrib_analysis = pd.concat(list_contrib_analysis_time_steps, ignore_index=True)
        else:
            contrib_analysis = None

        if len(list_req_technosphere_time_steps) > 0:
            df_req_technosphere = pd.concat(list_req_technosphere_time_steps, ignore_index=True)
        else:
            df_req_technosphere = None

        # Restore the original ESM variable values
        self.mapping = mapping_all_time_steps
        self.esm_db_name = original_esm_db_name
        self.results_path_file = original_results_path_file

        return impact_scores, contrib_analysis, df_req_technosphere

    def create_new_database_with_esm_results(
            self,
            esm_results: pd.DataFrame,
            esm_results_db_name: str = None,
            return_database: bool = False,
            *args, **kwargs
    ) -> Database | None:

        all_esm_results_databases = Database(db_as_list=[])

        # Store the original ESM variable values
        original_esm_db_name = self.esm_db_name
        if esm_results_db_name is not None:
            self.esm_results_db_name = esm_results_db_name
        original_esm_results_db_name = self.esm_results_db_name
        mapping_all_time_steps = self.mapping.copy()
        original_results_path_file = self.results_path_file

        self.year = self.time_steps[0]['year']
        self.esm_db_name += f'_{self.year}'
        self.esm_results_db_name += f'_{self.year}'
        self.results_path_file += f'{self.year}/'

        self.main_database = Database(db_as_list=[])  # Initialize main_database to empty Database
        self.esm_db = Database(db_as_list=[])  # Initialize esm_db to empty Database
        self.df_flows_set_to_zero = pd.DataFrame()  # Initialize df_flows_set_to_zero to empty DataFrame

        for i in range(len(self.time_steps)):
            time_step = self.time_steps[i]

            # Update the ESM variable values for the current time step
            if 'lifetime' in time_step:
                self.lifetime = time_step['lifetime']
            self.esm_db_name = self.esm_db_name.replace(str(self.year), str(time_step['year']))
            self.esm_results_db_name = self.esm_results_db_name.replace(str(self.year), str(time_step['year']))
            self.results_path_file = self.results_path_file.replace(str(self.year), str(time_step['year']))

            # Those will be loaded in the methods
            self.efficiency_differences_report = None
            self.df_flows_set_to_zero = None
            self.double_counting_removal_amount = None

            self.year = time_step['year']
            if 'model' in time_step:
                self.model = time_step['model']
            if 'main_database_name' in time_step:
                self.main_database_name = time_step['main_database_name']
            else:
                self.main_database_name = self.main_database.db_names

            if self.multi_regional:  # in multi-regional ESMs, files are read for each region in MultiRegionalESM
                df_flows_set_to_zero = None
            else:
                df_flows_set_to_zero = pd.read_csv(f'{self.results_path_file}removed_flows_list.csv')
                df_flows_set_to_zero['Year'] = self.year

            if self.operation_metrics_for_all_time_steps:
                if not self.multi_regional:  # in multi-regional ESMs, files are read for each region in MultiRegionalPathwayESM
                    self.df_flows_set_to_zero = pd.concat(
                        [self.df_flows_set_to_zero, df_flows_set_to_zero],
                        ignore_index=True,
                    )
                self.main_database += time_step['main_database']
                self.esm_db += Database(db_names=self.esm_db_name)
                self.mapping = mapping_all_time_steps[
                    (mapping_all_time_steps['Year'] == self.year)
                    | ((mapping_all_time_steps['Year'] < self.year) & (mapping_all_time_steps['Type'] == 'Operation'))
                    ].copy()
            else:
                self.df_flows_set_to_zero = df_flows_set_to_zero
                self.main_database = time_step['main_database']
                self.esm_db = Database(db_names=self.esm_db_name)
                self.mapping = mapping_all_time_steps[mapping_all_time_steps['Year'] == self.year].copy()

            if return_database:
                esm_results_db = super().create_new_database_with_esm_results(
                    return_database=return_database,
                    esm_results=esm_results[esm_results.Year == self.year],
                    *args, **kwargs
                )
                all_esm_results_databases += esm_results_db
            else:
                super().create_new_database_with_esm_results(
                    return_database=return_database,
                    esm_results=esm_results[esm_results.Year == self.year],
                    *args, **kwargs
                )

        # Restore the original ESM variable values
        self.mapping = mapping_all_time_steps
        self.esm_db_name = original_esm_db_name
        self.esm_results_db_name = original_esm_results_db_name
        self.results_path_file = original_results_path_file

        if return_database:
            return all_esm_results_databases

    def connect_esm_results_to_database(
            self,
            esm_results_db_name: str = None,
            specific_db_name: str = None,
            *args, **kwargs
    ) -> None:

        # Store the original ESM variable values
        original_esm_results_db_name = self.esm_results_db_name
        mapping_all_time_steps = self.mapping.copy()

        year = self.time_steps[0]['year']
        if esm_results_db_name is not None:
            self.esm_results_db_name = esm_results_db_name
        else:
            self.esm_results_db_name += f'_{year}'

        if specific_db_name is not None:
            super().connect_esm_results_to_database(specific_db_name=specific_db_name, *args, **kwargs)

        else:
            for i in range(len(self.time_steps)-1):  # Iterate over all time steps except the last one
                current_time_step = self.time_steps[i]
                next_time_step = self.time_steps[i+1]

                # Update the ESM variable values for the current time step
                self.esm_results_db_name = self.esm_results_db_name.replace(str(year), str(current_time_step['year']))

                # Results of time step i are injected in the database of time step i + 1
                year = current_time_step['year']
                self.main_database = next_time_step['main_database']
                self.model = current_time_step['model']
                if 'main_database_name' in next_time_step:
                    self.main_database_name = next_time_step['main_database_name']
                else:
                    self.main_database_name = self.main_database.db_names
                self.mapping = mapping_all_time_steps[mapping_all_time_steps['Year'] == year].copy()

                super().connect_esm_results_to_database(*args, **kwargs)

        # Restore the original ESM variable values
        self.mapping = mapping_all_time_steps
        self.esm_results_db_name = original_esm_results_db_name


class MultiRegionalPathwayESM(PathwayESM, MultiRegionalESM):
    """
    The MultiRegionalPathwayESM class inherits from the PathwayESM and MultiRegionalESM classes and is used to create
    the ESM databases, impact score dataframes, .dat files, etc. corresponding to all time steps and all regions of a
    multi-regional pathway ESM. Time steps are the outer loop (PathwayESM) and regions are the inner loop
    (MultiRegionalESM): one ESM database is created per time step, and it contains the datasets of all regions. Results
    are saved in results_path_file/year/region/. Impact scores dataframes have both a 'Year' and a 'Region' column.

    The initialization arguments are the ones of the PathwayESM class (time_steps, operation_metrics_for_all_time_steps)
    and of the MultiRegionalESM class (esm_locations, accepted_locations, locations_ranking), on top of the ones of the
    ESM class.
    """

    def __init__(
            self,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)

        # Efficiency dataframe of each region, with the efficiency ratios of the previous time steps
        self.efficiency_per_region = {}

    def _add_locations_and_regions_to_mapping(self) -> None:
        """
        Add the Location and Region columns to the mapping file (if missing) for all time steps at once. This avoids
        calling the change_location_mapping_file method within the loops over time steps and regions, where the mapping
        file only contains the current time step.

        :return: None (updates the mapping DataFrame)
        """
        if 'Location' not in self.mapping.columns or 'Region' not in self.mapping.columns:
            self.change_location_mapping_file()

    def create_esm_database(
            self,
            *args, **kwargs
    ) -> Database | None:

        self._add_locations_and_regions_to_mapping()

        return super().create_esm_database(*args, **kwargs)

    def compute_impact_scores(
            self,
            *args, **kwargs
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:

        self._add_locations_and_regions_to_mapping()

        return super().compute_impact_scores(*args, **kwargs)

    def create_new_database_with_esm_results(
            self,
            *args, **kwargs
    ) -> Database | None:

        self._add_locations_and_regions_to_mapping()

        self.efficiency_per_region = {}  # each region starts again from the original efficiency dataframe

        return super().create_new_database_with_esm_results(*args, **kwargs)

    def _correct_esm_and_lca_efficiency_differences(
            self,
            return_efficiency_report: bool = False,
            write_efficiency_report: bool = True,
            db_type: str = 'esm',
    ) -> None | pd.DataFrame:
        """
        With operation metrics for all time steps, the efficiency correction of the ESM results database adds the
        efficiency ratios of each time step as new columns of self.efficiency. As these ratios differ between regions,
        each region has its own efficiency dataframe, which is kept in self.efficiency_per_region from one time step to
        the next. See the ESM class for the description of the arguments.
        """

        if db_type != 'esm results' or not self.operation_metrics_for_all_time_steps:
            return super()._correct_esm_and_lca_efficiency_differences(
                return_efficiency_report=return_efficiency_report,
                write_efficiency_report=write_efficiency_report,
                db_type=db_type,
            )

        original_efficiency = self.efficiency
        self.efficiency = self.efficiency_per_region.get(self.esm_location, original_efficiency).copy()

        efficiency_report = super()._correct_esm_and_lca_efficiency_differences(
            return_efficiency_report=return_efficiency_report,
            write_efficiency_report=write_efficiency_report,
            db_type=db_type,
        )

        self.efficiency_per_region[self.esm_location] = self.efficiency  # efficiency ratios up to the current year
        self.efficiency = original_efficiency

        return efficiency_report

    def _correct_esm_and_lca_capacity_factor_differences(
            self,
            esm_results: pd.DataFrame,
            name_capacity_factor_difference_file: str,
            write_cp_report: bool = True,
    ) -> None:
        """
        In pathway ESMs, the capacity factor correction needs the removed flows with a 'Year' column, for all the years
        up to the current one when operation metrics for all time steps are used. They are read here for the current
        region. See the ESM class for the description of the arguments.
        """

        if self.operation_metrics_for_all_time_steps:
            years = [year for year in self.list_of_years if year <= self.year]
        else:
            years = [self.year]

        results_path_all_time_steps = Path(self.results_path_file).parents[1]  # results_path_file is .../year/region/

        list_df_flows_set_to_zero = []
        for year in years:
            df_flows_set_to_zero = pd.read_csv(
                results_path_all_time_steps / str(year) / self.esm_location / 'removed_flows_list.csv'
            )
            df_flows_set_to_zero['Year'] = year
            list_df_flows_set_to_zero.append(df_flows_set_to_zero)

        original_df_flows_set_to_zero = self.df_flows_set_to_zero
        self.df_flows_set_to_zero = pd.concat(list_df_flows_set_to_zero, ignore_index=True)

        super()._correct_esm_and_lca_capacity_factor_differences(
            esm_results=esm_results,
            name_capacity_factor_difference_file=name_capacity_factor_difference_file,
            write_cp_report=write_cp_report,
        )

        self.df_flows_set_to_zero = original_df_flows_set_to_zero