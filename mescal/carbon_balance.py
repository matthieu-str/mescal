import pandas as pd
from .database import Database
from pathlib import Path

CORRECTION_FLOW_COMMENT = 'Correction flow added for carbon balance'
REMOVED_UPTAKE_COMMENT = 'Set to zero: double counted with the carbon inputs of the ESM (carbon balance).'
ACT_COMMENT = 'Correction flows of direct carbon emissions (CO2, CO, CH4) have been added for carbon balance.'

# Biosphere flows of the carbon balance, and the emission flow (carbon category) they are counted in
BIOSPHERE_CARBON_FLOWS = {
    'Carbon dioxide, fossil': 'Carbon dioxide, fossil',
    'Carbon dioxide, non-fossil': 'Carbon dioxide, biogenic',
    'Carbon dioxide, non-fossil, resource correction': 'Carbon dioxide, biogenic',
    'Carbon dioxide, to soil or biomass stock': 'Carbon dioxide, biogenic',
    'Carbon dioxide, from soil or biomass stock': 'Carbon dioxide, biogenic',
    'Carbon dioxide, in air': 'Carbon dioxide, biogenic',
    'Carbon monoxide, fossil': 'Carbon monoxide, fossil',
    'Carbon monoxide, non-fossil': 'Carbon monoxide, biogenic',
    'Carbon monoxide, from soil or biomass stock': 'Carbon monoxide, biogenic',
    'Methane, fossil': 'Methane, fossil',
    'Methane, non-fossil': 'Methane, biogenic',
    'Methane, from soil or biomass stock': 'Methane, biogenic',
}
UPTAKE_KW = ('in air', 'resource correction', 'to soil or biomass stock')  # resource-like carbon uptakes
DOUBLE_COUNTED_UPTAKE_KW = ('in air', 'resource correction')  # resource-like uptakes double counted with ESM inputs

def _solve_carbon_balance(
        self,
        write_carbon_balance_report: bool = True,
        return_carbon_balance_report: bool = False,
        co2_flows: list[str] = None,
        db_type: str = 'esm',
) -> pd.DataFrame | None:
    """
    This method aims to correct the potential carbon imbalances occurring during the ESM-LCA coupling. The balance is
    evaluated between the input and output flows contained in the model file, associated with carbon content values
    given in the carbon_content file, and the direct carbon emissions (CO2, CO, and CH4). For each technology and
    carbon type (fossil or biogenic), the direct carbon emissions are set to the amount of carbon that leaves the
    process without being in a product:
    - the CO and CH4 emissions are scaled with the carbon of the non-CO2 inputs (e.g., fuels), keeping the CO2/CO/CH4
      ratios of the existing emissions of the LCI dataset (both carbon types together). For technologies with CO2
      outputs (e.g., captured CO2), whose dataset may or may not include the capture, the CO and CH4 totals of the
      dataset are kept, and only split between carbon types pro rata of the fuels,
    - the CO2 emissions close the balance, which accounts for captured, stored or leaked CO2 (CO2 flows).
    Correction flows (positive or negative) are added to the first layer of the LCI dataset. Emissions cannot become
    negative. For technologies with a biogenic carbon input or a CO2 input in the ESM, the carbon uptakes of the LCI
    dataset ('Carbon dioxide, in air', 'Carbon dioxide, non-fossil, resource correction', and negative emissions) are
    set to zero, as they are double counted with the ESM flows. Additional carbon inputs or outputs can be given in the
    tech_specifics file ('Carbon balance (add correction flow)', with the amount in kg C / ESM output unit, negative
    for an input and positive for an output), e.g., for carbon carriers out of the scope of the ESM or not in the LCI dataset.
    Technosphere exchanges of the LCI datasets that were not removed during the double-counting removal step, and whose
    product is in the carbon_content file (with the carbon content per unit of the exchange, e.g., 'kg C/kilogram'),
    are also part of the balance: waste flows (negative exchanges, cut-off system model) are carbon outputs, like
    products, and other inputs (positive exchanges, e.g., limestone) are carbon inputs. Links between foreground
    layers are not counted, as each layer is scanned itself. Inputs and waste flows missing from the carbon_content
    file are listed in warnings. The optional 'Direction' column of the carbon_content file ('Input', 'Output', or
    'Both') restricts the side on which such a flow is counted, e.g., a waste counted as the output of the process that
    produces it, but not as the input of the process that treats it. As a safeguard, technologies without any carbon
    input in the ESM (LCA uptakes and additional carbon flows included) are not corrected, whatever their LCI inputs:
    their existing emissions might come from carbon sources that are not covered by the carbon_content file.

    :param write_carbon_balance_report: if True, the report is written in the results folder
    :param return_carbon_balance_report: if True, the report is returned
    :param co2_flows: ESM flows of CO2 used as a product, i.e., CO2 consumed by a process (input) or captured/stored
        CO2 (output). They are accounted in the carbon balance like other inputs and products, but are never
        emissions. Any imbalance they cause (e.g., storage leak, losses in CO2 conversion) is corrected with CO2 only,
        not with CO or CH4. Default: flows of the carbon_content file starting with 'CO2'.
    :param db_type: type of database on which the carbon balance is applied, can be either 'esm' or 'esm results'.
        With 'esm results', the balance is not solved again: the changes made in the ESM database (correction flows
        and removed carbon uptakes) are re-applied to the corresponding datasets of the ESM results database.
    :return: a pandas dataframe summarizing the correction flows that have been added to LCI datasets (with
        'esm results', a dataframe listing the changes re-applied to the ESM results database).
    """
    if db_type == 'esm results':
        changes = _apply_carbon_balance_to_esm_results_db(self)
        if write_carbon_balance_report:
            Path(self.results_path_file).mkdir(parents=True, exist_ok=True)
            changes.to_csv(f'{self.results_path_file}carbon_balance_esm_results.csv', index=False)
        if return_carbon_balance_report:
            return changes
        return None
    elif db_type != 'esm':
        raise ValueError(f'db_type must be either "esm" or "esm results", not "{db_type}".')

    # Store frequently accessed instance variables in local variables inside a method if they don't need to be modified
    mapping = self.mapping
    unit_conversion = self.unit_conversion
    if self.df_activities_subject_to_double_counting is None:
        self.df_activities_subject_to_double_counting = pd.read_csv(f"{self.results_path_file}activities_subject_to_double_counting.csv")
    activities_subject_to_double_counting = self.df_activities_subject_to_double_counting
    db_dict_code = self.main_database.db_as_dict_code
    esm_db_name = self.esm_db_name
    model = self.model
    carbon_content = self.carbon_content
    biosphere_db_name = self.biosphere_db_name
    if self.biosphere_db is None:
        self.biosphere_db = Database(biosphere_db_name)
    biosphere_db = self.biosphere_db
    df_tech_specifics = self.tech_specifics

    no_carbon_balance_list = list(df_tech_specifics[df_tech_specifics.Specifics.isin([
        'No carbon balance', 'No double-counting removal',
    ])].Name)

    carbon_emission_flows = [  # we only consider carbon emissions from CO2, CO, and CH4
        'Carbon dioxide, fossil',
        'Carbon dioxide, biogenic',
        'Carbon monoxide, fossil',
        'Carbon monoxide, biogenic',
        'Methane, fossil',
        'Methane, biogenic',
    ]

    if co2_flows is None:
        co2_flows = [i for i in carbon_content.Flow.unique() if str(i).startswith('CO2')]
        self.logger.warning(
            'By default, the flows starting with "CO2" in the carbon_content file are considered as ESM flows of CO2 '
            'used as a product, i.e., CO2 consumed by a process (input) or captured/stored CO2 (output). Flows of emitted '
            'CO2 can simply be removed from the carbon_content file.')

    # Species and biosphere flow used for correction flows, for each carbon emission flow of the balance
    carbon_emission_species = {
        'Carbon dioxide, fossil': ('CO2', 'Carbon dioxide, fossil'),
        'Carbon dioxide, biogenic': ('CO2', 'Carbon dioxide, non-fossil'),
        'Carbon monoxide, fossil': ('CO', 'Carbon monoxide, fossil'),
        'Carbon monoxide, biogenic': ('CO', 'Carbon monoxide, non-fossil'),
        'Methane, fossil': ('CH4', 'Methane, fossil'),
        'Methane, biogenic': ('CH4', 'Methane, non-fossil'),
    }

    missing_carbon_flows = [i for i in carbon_emission_flows if i not in carbon_content.Flow.unique()]
    if len(missing_carbon_flows) > 0:
        raise ValueError(
            f'The following carbon flows are missing from your carbon_content dataframe: {missing_carbon_flows}')

    carbon_content_dict = dict(zip(carbon_content.Flow, carbon_content.carbon_content))

    missing_carbon_types = carbon_content[
        (carbon_content.carbon_content != 0) & carbon_content.Type.isna()]
    if len(missing_carbon_types) > 0:
        raise ValueError(f'A carbon type must be added to the following flows: {missing_carbon_types.Flow.unique()}')

    all_carbon_types = list(self.carbon_content[(self.carbon_content.carbon_content != 0)].Type.unique())
    wrong_carbon_types = [i for i in all_carbon_types if i not in ['Fossil', 'Biogenic', 'Both']]
    if len(wrong_carbon_types) > 0:
        raise ValueError(f'The "Type" column of the carbon_content dataframe can only contain "Fossil", '
                         f'"Biogenic", or "Both". The following types are not accepted: {wrong_carbon_types}')

    # Optional 'Direction' column: side(s) of the balance on which an LCI technosphere flow is counted ('Input',
    # 'Output', or 'Both'; empty means 'Both'). E.g., a waste is a carbon output of the process that produces it, but
    # it is also the input of the process that treats it, where its carbon is often already in the ESM (e.g., WASTE).
    direction_dict = {}
    if 'Direction' in carbon_content.columns:
        direction_dict = dict(zip(carbon_content.Flow, carbon_content.Direction.fillna('Both')))
        wrong_directions = sorted(set(direction_dict.values()) - {'Input', 'Output', 'Both'})
        if len(wrong_directions) > 0:
            raise ValueError(f'The "Direction" column of the carbon_content dataframe can only contain "Input", '
                             f'"Output", or "Both". The following directions are not accepted: {wrong_directions}')

    potentially_conflicting_tech_specifics = [i for i in ['Biofuel', 'Carbon flows', 'Add CC', 'Add CO2', 'DAC']
                                              if i in df_tech_specifics.Specifics.unique()]
    if len(potentially_conflicting_tech_specifics) > 0:
        self.logger.warning('Pay attention when solving the carbon balance while using the following tech_specifics, '
                            f'as they might be conflicting: {potentially_conflicting_tech_specifics}')

    # Technologies with a biogenic carbon input (e.g., biomass) or a CO2 input (e.g., captured CO2) in the ESM: the
    # carbon uptakes of their LCI datasets (e.g., carbon content of the feedstock) are double counted with the ESM
    # flows, and are therefore set to zero
    uptake_input_flows = list(carbon_content[
        (carbon_content.Type == 'Biogenic') & (carbon_content.carbon_content > 0)].Flow.unique()) + list(co2_flows)
    techs_with_double_counted_uptakes = set(
        model[model.Flow.isin(uptake_input_flows) & (model.Amount < 0)].Name) - set(no_carbon_balance_list)
    removed_uptakes = {}  # kg C / ESM output unit, per technology

    carbon_emissions_dict = {}
    carbon_uptakes_dict = {}  # uptakes are kept apart from emissions: they are carbon inputs, and are not corrected
    # Carbon out of the ESM scope: they can be input flows (kg of input / ESM output unit, negative: inputs) or waste
    # flows (kg of waste / ESM output unit, positive: outputs), per technology
    carbon_out_of_esm_scope_dict = {}
    ignored_waste = []
    ignored_inputs = []
    carbon_unit_dict = (dict(zip(carbon_content.Flow, carbon_content.Unit))
                        if 'Unit' in carbon_content.columns else {})

    for tech in mapping[mapping.Type == 'Operation'].Name.unique():
        carbon_emissions_dict[tech] = {f: 0 for f in carbon_emission_flows}  # Initializing the dict of carbon emissions
        carbon_uptakes_dict[tech] = {f: 0 for f in carbon_emission_flows}
        carbon_out_of_esm_scope_dict[tech] = {}

        # Emissions in LCA datasets are per FU
        # We need the factor to convert them per ESM out unit
        unit_conversion_factor = unit_conversion[
            (unit_conversion['Name'] == tech)
            & (unit_conversion['Type'] == 'Operation')
        ]['Value'].iloc[0]

        foreground = activities_subject_to_double_counting[
            (activities_subject_to_double_counting['Name'] == tech)
            & (activities_subject_to_double_counting['Type'] == 'Operation')
        ][['Activity code', 'Amount']]

        # The first layer of the activity might be missing from the previous list, for instance, in case of market dataset.
        # This layer should in principle not contain carbon emissions, except for correction flows.
        # Therefore, we add it if it is missing from the list.
        tech_new_code = mapping[(mapping['Name'] == tech) & (mapping['Type'] == 'Operation')]['New_code'].iloc[0]
        tech_own_row = {'Activity code': tech_new_code, 'Amount': 1.0}
        if tech_new_code not in list(foreground['Activity code'].unique()):
            foreground = pd.concat([foreground, pd.DataFrame([tech_own_row])], ignore_index=True)

        for (code, layer_amount) in foreground.itertuples(index=False, name=None):
            act = db_dict_code[(esm_db_name, code)]

            # Every carbon emission is categorized between CO2, CO, and CH4
            # And between fossil and biogenic carbon
            for exc in [i for i in act['exchanges'] if i['type'] == 'biosphere']:
                c_category = BIOSPHERE_CARBON_FLOWS.get(exc['name'])
                if c_category is None:
                    continue

                # Carbon uptakes (i.e., carbon inputs) are resource-like flows (e.g., 'Carbon dioxide, in air'), or
                # negative emissions (e.g., captured CO2 in premise DAC datasets or after change_dac_biogenic_carbon_flow).
                # Correction flows added by this method are emissions, even when they are negative.
                is_resource_uptake = any(k in exc['name'] for k in UPTAKE_KW)
                is_negative_emission = (
                        (exc['amount'] < 0) & (not is_resource_uptake)
                        & (exc.get('comment') != CORRECTION_FLOW_COMMENT)
                )
                amount = layer_amount * exc['amount'] * unit_conversion_factor * (-1 if is_resource_uptake else 1)

                if (tech in techs_with_double_counted_uptakes) & _is_double_counted_uptake(exc):
                    removed_uptakes[tech] = removed_uptakes.get(tech, 0) - amount * carbon_content_dict[c_category]
                    exc['amount'] = 0
                    exc['comment'] = (REMOVED_UPTAKE_COMMENT + ' ' + (exc.get('comment') or '')).strip()
                elif is_resource_uptake | is_negative_emission:
                    carbon_uptakes_dict[tech][c_category] += amount
                else:
                    carbon_emissions_dict[tech][c_category] += amount

            # Technosphere exchanges out of the ESM scope: waste flows (negative exchanges, cut-off system model) and
            # other inputs (positive exchanges). Exchanges set to zero by the double-counting removal are present in
            # the ESM, hence ignored. Links between foreground layers (relinked to the ESM database during the
            # double-counting removal) are not inputs, as each layer is scanned itself.
            for exc in [i for i in act['exchanges'] if
                        i['type'] == 'technosphere' and i['amount'] != 0
                        and i.get('database') != esm_db_name]:
                product = exc.get('product')
                direction = 'Input' if exc['amount'] > 0 else 'Output'
                if direction_dict.get(product, 'Both') not in [direction, 'Both']:
                    continue  # counted on the other side of the balance only
                if product in carbon_content_dict:
                    expected_unit = carbon_unit_dict.get(product)
                    if isinstance(expected_unit, str) and expected_unit != f"kg C/{exc['unit']}":
                        raise ValueError(
                            f'The unit of the flow "{product}" in the carbon_content file ({expected_unit}) does not '
                            f'match the unit of the exchange in the LCI dataset of {tech} (kg C/{exc["unit"]}).')
                    carbon_out_of_esm_scope_dict[tech][product] = (
                            carbon_out_of_esm_scope_dict[tech].get(product, 0)
                            + layer_amount * -1.0 * exc['amount'] * unit_conversion_factor)

                elif exc['unit'] in ['kilogram', 'cubic meter']:
                    if exc['amount'] < 0:
                        ignored_waste.append(product)
                    else:
                        ignored_inputs.append(product)

    carbon_emissions_df = pd.DataFrame(
        [(name, flow, value)
         for carbon_dict in [carbon_emissions_dict, carbon_uptakes_dict, carbon_out_of_esm_scope_dict]
         for name, flows in carbon_dict.items()
         for flow, value in flows.items()],
        columns=["Name", "Flow", "Amount"]
    )

    carbon_balance = pd.merge(
        pd.concat([
            model[
                (model.Name.isin(mapping[mapping.Type == 'Operation'].Name.unique()))
                & (model.Flow.isin(carbon_content.Flow.unique()))
            ], carbon_emissions_df]),
        carbon_content[['Flow', 'carbon_content', 'Type']],
        on='Flow',
        how='left',
    )

    # Additional carbon flows given by the user in tech_specifics (kg C / ESM output unit; negative: input, positive:
    # output), e.g., carbon carriers out of the scope of the ESM, or not included in the LCI dataset.
    # Their carbon type is deduced from the other side of the balance, as for 'Both' flows.
    additional_carbon_flows = df_tech_specifics[
        (df_tech_specifics.Specifics == 'Carbon balance (add correction flow)')
        & df_tech_specifics.Name.isin(mapping[mapping.Type == 'Operation'].Name)
    ][['Name', 'Amount']].astype({'Amount': float})
    carbon_balance = pd.concat([
        carbon_balance,
        additional_carbon_flows.assign(Flow='Additional carbon flow', carbon_content=1.0, Type='Both'),
    ], ignore_index=True)

    carbon_balance['C'] = carbon_balance['Amount'] * carbon_balance['carbon_content']
    carbon_balance = _split_both_flows(carbon_balance, carbon_emission_flows)

    flow = carbon_balance['Flow']
    is_emission = flow.isin(carbon_emission_flows)
    is_co2_flow = flow.isin(co2_flows)
    waste_flows = {f for flows in carbon_out_of_esm_scope_dict.values() for f in flows if flows[f] > 0}
    input_flows_out_of_esm = {f for flows in carbon_out_of_esm_scope_dict.values() for f in flows if flows[f] < 0}
    is_waste = flow.isin(waste_flows)
    is_input_out_of_esm = flow.isin(input_flows_out_of_esm)
    carbon_balance_grouped = carbon_balance.groupby(['Name', 'Type'])['C'].agg(
        C_net='sum',
        C_in=lambda s: s[s < 0].sum(),
        C_in_esm=lambda s: s[(s < 0) & ~is_input_out_of_esm.loc[s.index]].sum(),
        C_in_not_esm=lambda s: s[(s < 0) & is_input_out_of_esm.loc[s.index]].sum(),
        C_out=lambda s: s[s > 0].sum(),
        C_out_emissions=lambda s: s[(s > 0) & is_emission.loc[s.index]].sum(),
        C_out_products=lambda s: s[(s > 0) & ~is_emission.loc[s.index] & ~is_co2_flow.loc[s.index]].sum(),
        # Waste flows are products of the balance (carbon that is not emitted), reported apart
        C_out_waste=lambda s: s[(s > 0) & is_waste.loc[s.index]].sum(),
        # CO2 flows are products (consumed or captured/stored CO2), not emissions: they are kept apart from the
        # other products only to exclude them from the carbon driving CO and CH4 emissions
        C_in_co2_flows=lambda s: s[(s < 0) & is_co2_flow.loc[s.index]].sum(),
        C_out_co2_flows=lambda s: s[(s > 0) & is_co2_flow.loc[s.index]].sum(),
        C_additional=lambda s: s[flow.loc[s.index] == 'Additional carbon flow'].sum(),
    ).reset_index()
    c_in_esm_per_tech = carbon_balance_grouped.groupby('Name')['C_in_esm'].sum()

    # Carbon of the non-CO2 inputs (e.g., fuels), minus the carbon of the non-CO2 products, per technology and type
    carbon_balance_grouped['C_fuels'] = (-(carbon_balance_grouped['C_in'] - carbon_balance_grouped['C_in_co2_flows']
                                           + carbon_balance_grouped['C_out_products'])).clip(lower=0)
    c_fuels_per_tech = carbon_balance_grouped.groupby('Name')['C_fuels'].sum()
    # Technologies with CO2 outputs (e.g., captured CO2): their LCI datasets may already include the capture or not
    capture_technos = set(carbon_balance_grouped[carbon_balance_grouped['C_out_co2_flows'] > 0].Name)

    # Removed uptakes are reported with the carbon type(s) of the ESM inputs they are double counted with
    uptake_inputs = carbon_balance[carbon_balance.Flow.isin(uptake_input_flows) & (carbon_balance['C'] < 0)]
    uptake_inputs_shares = uptake_inputs.groupby(['Name', 'Type'])['C'].sum().div(
        uptake_inputs.groupby('Name')['C'].sum(), level='Name')
    removed_uptakes_per_type = {
        (name, c_type): removed_uptakes[name] * share for (name, c_type), share in uptake_inputs_shares.items()
        if name in removed_uptakes
    }

    # Groups without any carbon flow are skipped. Balanced groups are kept for the report, but are not corrected.
    carbon_balance_grouped = carbon_balance_grouped[(carbon_balance_grouped['C_in'] != 0) | (carbon_balance_grouped['C_out'] != 0)]

    # Existing carbon emissions (uptakes excluded) per technology, carbon type and species (kg C / ESM output unit)
    emissions = carbon_balance[is_emission & (carbon_balance['C'] > 0)].copy()
    emissions['Species'] = emissions['Flow'].apply(lambda x: carbon_emission_species[x][0])
    existing_emissions = emissions.groupby(['Name', 'Type', 'Species'])['C'].sum()
    speciation_per_tech = {
        name: group.droplevel('Name').to_dict()
        for name, group in existing_emissions.groupby(level=['Name', 'Species']).sum().groupby(level='Name')
    }
    # Adding correction flows in the datasets that present an imbalance
    act_comment = ACT_COMMENT
    carbon_balance_report = []
    positive_imbalance_technos = []

    for row in carbon_balance_grouped.itertuples(index=False):
        tech_new_code = mapping[(mapping['Name'] == row.Name) & (mapping['Type'] == 'Operation')]['New_code'].iloc[0]
        act = db_dict_code[(esm_db_name, tech_new_code)]
        unit_conversion_factor = unit_conversion[
            (unit_conversion['Name'] == row.Name)
            & (unit_conversion['Type'] == 'Operation')
        ]['Value'].iloc[0]

        existing = {s: existing_emissions.get((row.Name, row.Type, s), 0) for s in ['CO2', 'CO', 'CH4']}
        new = existing.copy()

        if row.Name in no_carbon_balance_list:
            comment = 'Exception list (tech_specifics file).'
        elif abs(row.C_net) <= 1e-9 * abs(row.C_in):  # numerical tolerance
            comment = 'Balanced: no correction.'
        elif c_in_esm_per_tech[row.Name] == 0:
            # when no carbon input is detected (for both biogenic and fossil), we do not remove the existing emissions,
            # as they might come from legitimate sources that are out of the scope of the ESM
            comment = 'No carbon input detected: as a safeguard, we do not remove the existing emissions. '
        else:
            comment = ''
            # Carbon that must be emitted: all carbon inputs minus carbon in products and in CO2 flows
            c_target = -(row.C_in + row.C_out_products + row.C_out_co2_flows)

            if c_target <= 1e-9 * abs(row.C_in):  # no carbon left for direct emissions
                new = {s: 0 for s in new}
                if c_target < -1e-9 * abs(row.C_in):
                    positive_imbalance_technos.append(row.Name)
                    comment = 'More carbon in outputs than inputs: carbon emissions set to zero. '
            else:
                # Speciation (share of carbon in CO2, CO and CH4) of the existing emissions of the technology, for
                # both carbon types, as it depends on the combustion process and not on the origin of carbon
                speciation = speciation_per_tech.get(row.Name, {})
                if sum(speciation.values()) == 0:
                    speciation = {'CO2': 1, 'CO': 0, 'CH4': 0}
                    comment = 'No existing carbon emissions: CO2 only.'
                speciation = {s: speciation.get(s, 0) / sum(speciation.values()) for s in ['CO2', 'CO', 'CH4']}

                if row.Name in capture_technos:
                    # CO and CH4 emissions are not affected by the capture, and the dataset may or may not include it:
                    # their totals in the dataset are kept, and split between carbon types pro rata of the fuels
                    fuels_share = row.C_fuels / c_fuels_per_tech[row.Name] if c_fuels_per_tech[row.Name] > 0 else 0
                    for s in ['CO', 'CH4']:
                        new[s] = speciation_per_tech.get(row.Name, {}).get(s, 0) * fuels_share
                else:
                    # CO and CH4 emissions follow the non-CO2 inputs (e.g., fuels)
                    new['CO'] = row.C_fuels * speciation['CO']
                    new['CH4'] = row.C_fuels * speciation['CH4']

                # CO2 emissions close the balance
                if new['CO'] + new['CH4'] > c_target:  # e.g., more captured CO2 than existing CO2 emissions
                    factor = c_target / (new['CO'] + new['CH4'])
                    new['CO'] *= factor
                    new['CH4'] *= factor
                    comment += 'CO2 emissions set to zero, CO and CH4 emissions reduced to close the balance. '
                new['CO2'] = c_target - new['CO'] - new['CH4']

        # Correction flows (kg of species / LCA output unit)
        corrections = {}
        for c_category, (species, name) in carbon_emission_species.items():
            if not c_category.endswith(row.Type.lower()):
                continue
            amount = (new[species] - existing[species]) / carbon_content_dict[c_category] / unit_conversion_factor
            corrections[species] = amount
            if abs(amount) < 1e-12:
                continue

            act['exchanges'].append(_correction_flow(name, amount, biosphere_db, biosphere_db_name))

        if any(abs(v) >= 1e-12 for v in corrections.values()) and act_comment not in (act.get('comment') or ''):
            act['comment'] = (act_comment + ' ' + (act.get('comment') or '')).strip()

        carbon_balance_report.append([
            row.Name,
            row.Type,
            row.C_net,
            row.C_in,
            row.C_in_esm,
            row.C_in_not_esm,
            row.C_out,
            row.C_out_products,
            row.C_out_waste,
            row.C_out_emissions,
            sum(new.values()),
            row.C_in_co2_flows,
            row.C_out_co2_flows,
            removed_uptakes_per_type.get((row.Name, row.Type), 0),
            corrections.get('CO2', 0),
            corrections.get('CO', 0),
            corrections.get('CH4', 0),
            comment.strip(),
        ])

    if positive_imbalance_technos:
        self.logger.warning(
            "Technologies with a positive carbon imbalance (i.e., more carbon in outputs than inputs). Direct carbon "
            f"emissions for these technologies have been set to zero: {sorted(set(positive_imbalance_technos))}")

    if ignored_waste:
        self.logger.warning(
            "Waste flows that have been identified in your foreground system, but are missing from the carbon_content "
            "file. If some contain carbon that should be part of the balance, please add them to the file: "
            f"{sorted(set(ignored_waste))}"
        )

    if ignored_inputs:
        self.logger.warning(
            "Input flows that are missing from the ESM (i.e., they were not set to zero during the double-counting "
            "removal step) and have been identified in your foreground system, but are missing from the carbon_content "
            "file. If some contain carbon that should be part of the balance, please add them to the file: "
            f"{sorted(set(ignored_inputs))}"
        )

    carbon_balance_report = pd.DataFrame(data=carbon_balance_report, columns=[
        'Name',
        'Carbon type',
        'Net carbon (kg C / ESM output unit)',
        'Carbon in (kg C / ESM output unit)',
        'Carbon in (excl. LCI technosphere inputs) (kg C / ESM output unit)',
        'Carbon in (LCI technosphere inputs) (kg C / ESM output unit)',
        'Carbon out (kg C / ESM output unit)',
        'Carbon out (products only) (kg C / ESM output unit)',
        'Carbon out (waste flows only) (kg C / ESM output unit)',
        'Carbon out (emissions only) (kg C / ESM output unit)',
        'Carbon out (emissions only) after correction (kg C / ESM output unit)',
        'CO2 in (as a product) (kg C / ESM output unit)',
        'CO2 out (as a product) (kg C / ESM output unit)',
        'Removed carbon uptakes (kg C / ESM output unit)',
        'CO2 correction flow (kg CO2 / LCA output unit)',
        'CO correction flow (kg CO / LCA output unit)',
        'CH4 correction flow (kg CH4 / LCA output unit)',
        'Comment',
    ])

    carbon_balance_report_all = carbon_balance_report.groupby('Name').sum().reset_index()
    carbon_balance_report_all['Carbon type'] = 'Both'
    carbon_balance_report_all['Comment'] = ''
    carbon_balance_report = pd.concat([
        carbon_balance_report,
        carbon_balance_report_all
    ], ignore_index=True).sort_values(['Name', 'Carbon type'])
    carbon_balance_report['|Net carbon| / Carbon in (%)'] = carbon_balance_report.apply(
        lambda x: 100 * abs(x['Net carbon (kg C / ESM output unit)'] / x['Carbon in (kg C / ESM output unit)'])
        if x['Carbon in (kg C / ESM output unit)'] != 0 else None, axis=1)

    if write_carbon_balance_report:
        Path(self.results_path_file).mkdir(parents=True, exist_ok=True)
        carbon_balance_report.to_csv(f'{self.results_path_file}carbon_balance.csv', index=False)

    if return_carbon_balance_report:
        return carbon_balance_report


def _split_both_flows(carbon_balance: pd.DataFrame, carbon_emission_flows: list[str]) -> pd.DataFrame:
    """
    Split 'Both' flows between fossil and biogenic carbon, pro rata of the carbon types found on the other side of
    the balance: an output takes the carbon types of the inputs (ESM inputs and LCA uptakes), an input takes the
    carbon types of the outputs (ESM flows only). Fossil is the default when no reference is found.
    """
    carbon_balance = carbon_balance.copy()

    # Reference flows: known carbon type and non-zero carbon. Emission flows are only kept if they are uptakes.
    known = carbon_balance[
        carbon_balance['Type'].isin(['Fossil', 'Biogenic'])
        & (carbon_balance['C'] != 0)
        & ((carbon_balance['C'] < 0) | (~carbon_balance['Flow'].isin(carbon_emission_flows)))
    ].copy()
    known['Side'] = known['C'].apply(lambda c: 'Input' if c < 0 else 'Output')
    known['C'] = known['C'].abs()
    known['Share'] = known['C'] / known.groupby(['Name', 'Side'])['C'].transform('sum')
    shares = known.groupby(['Name', 'Side', 'Type'])['Share'].sum().reset_index()

    both = carbon_balance[carbon_balance['Type'] == 'Both'].drop(columns=['Type'])
    # An output 'Both' flow looks at the inputs, and an input 'Both' flow looks at the outputs
    both['Side'] = both['Amount'].apply(lambda a: 'Input' if a > 0 else 'Output')
    both = both.merge(shares, on=['Name', 'Side'], how='left')
    both['Type'] = both['Type'].fillna('Fossil')  # no reference on the other side: fossil by default
    both['Share'] = both['Share'].fillna(1.0)
    both['Amount'] = both['Amount'] * both['Share']
    both['C'] = both['C'] * both['Share']

    return pd.concat([
        carbon_balance[carbon_balance['Type'] != 'Both'],
        both.drop(columns=['Side', 'Share']),
    ], ignore_index=True)

def _apply_carbon_balance_to_esm_results_db(self) -> pd.DataFrame:
    """
    Re-apply the changes of the carbon balance to the ESM results database, from the carbon balance report written when
    creating the ESM database (carbon_balance.csv in the results folder). The datasets of the ESM results database are
    new copies of the original LCI datasets, so the carbon balance is not solved again: the same changes are made, after
    the efficiency correction (if applied, similarly as in the ESM database).
    - Correction flows (CO2, CO, CH4) of the report are added to the first layer of each technology, found by its code
      (New_code in the mapping), as its name is changed in the ESM results database (technology name, and the year if
      needed).
    - For technologies with removed carbon uptakes in the report, the uptakes double-counted with the ESM inputs are set
      to zero again, with the same rule as in the ESM database, in the first layer and in the other foreground layers
      (activities subject to double counting, found by name, product and location, which are not changed in the ESM
      results database).
    This function is called by _solve_carbon_balance with db_type='esm results'.

    :return: dataframe listing the changes made in the ESM results database
    """
    report_path = Path(f'{self.results_path_file}carbon_balance.csv')
    if not report_path.is_file():
        raise FileNotFoundError(
            f'The carbon balance report ({report_path}) is needed to harmonize the carbon balance of the ESM results '
            f'database: write it when creating the ESM database (by providing the carbon_content file), or set '
            f'harmonize_carbon_balance_with_esm to False in create_new_database_with_esm_results.')
    report = pd.read_csv(report_path)
    report = report[report['Carbon type'].isin(['Fossil', 'Biogenic'])]  # 'Both' rows are the sums of the two types

    correction_columns = {
        'CO2': 'CO2 correction flow (kg CO2 / LCA output unit)',
        'CO': 'CO correction flow (kg CO / LCA output unit)',
        'CH4': 'CH4 correction flow (kg CH4 / LCA output unit)',
    }
    correction_flow_names = {
        ('CO2', 'Fossil'): 'Carbon dioxide, fossil', ('CO2', 'Biogenic'): 'Carbon dioxide, non-fossil',
        ('CO', 'Fossil'): 'Carbon monoxide, fossil', ('CO', 'Biogenic'): 'Carbon monoxide, non-fossil',
        ('CH4', 'Fossil'): 'Methane, fossil', ('CH4', 'Biogenic'): 'Methane, non-fossil',
    }
    corrections_per_tech = {}  # in the order of the report, i.e., the order of the ESM database
    for _, row in report.iterrows():
        for species, column in correction_columns.items():
            if abs(row[column]) >= 1e-12:
                corrections_per_tech.setdefault(row['Name'], []).append(
                    (correction_flow_names[(species, row['Carbon type'])], row[column]))
    techs_with_removed_uptakes = set(report[report['Removed carbon uptakes (kg C / ESM output unit)'] != 0].Name)

    if len(corrections_per_tech) + len(techs_with_removed_uptakes) == 0:
        self.logger.warning('No carbon balance changes found in the carbon balance report: the ESM results database is '
                            'not changed.')
        return pd.DataFrame(columns=['Activity', 'Code', 'Flow', 'Amount', 'Change'])

    mapping = self.mapping
    esm_results_db_name = self.esm_results_db_name
    biosphere_db_name = self.biosphere_db_name
    if self.biosphere_db is None:
        self.biosphere_db = Database(biosphere_db_name)
    biosphere_db = self.biosphere_db

    if len(techs_with_removed_uptakes) > 0:
        if self.df_activities_subject_to_double_counting is None:
            self.df_activities_subject_to_double_counting = pd.read_csv(
                f"{self.results_path_file}activities_subject_to_double_counting.csv")
        activities_subject_to_double_counting = self.df_activities_subject_to_double_counting
        # The ESM database gives the name, product and location of the foreground layers
        esm_db = self.esm_db if self.esm_db is not None else Database(self.esm_db_name)
        esm_dict_code = {a['code']: a for a in esm_db.db_as_list}

    # Computed once, as the database dictionaries are rebuilt at each call
    results_acts = [a for a in self.main_database.db_as_list if a['database'] == esm_results_db_name]
    results_dict_code = {a['code']: a for a in results_acts}
    results_dict_name = {(a['name'], a['reference product'], a['location']): a for a in results_acts}

    changes = []
    layers_not_found = set()

    for tech in [t for t in report.Name.unique() if t in corrections_per_tech or t in techs_with_removed_uptakes]:
        tech_new_code = mapping[(mapping['Name'] == tech) & (mapping['Type'] == 'Operation')]['New_code'].iloc[0]
        if tech_new_code not in results_dict_code:
            continue  # no production in the ESM results: no dataset in the ESM results database
        act = results_dict_code[tech_new_code]

        # Carbon uptakes set to zero again, in all the foreground layers, before adding the correction flows
        if tech in techs_with_removed_uptakes:
            layers = {id(act): act}
            codes = activities_subject_to_double_counting[
                (activities_subject_to_double_counting['Name'] == tech)
                & (activities_subject_to_double_counting['Type'] == 'Operation')
            ]['Activity code']
            for code in [c for c in codes if c != tech_new_code]:
                esm_layer = esm_dict_code.get(code)
                key = None if esm_layer is None else (
                    esm_layer['name'], esm_layer['reference product'], esm_layer['location'])
                if key in results_dict_name:
                    layers[id(results_dict_name[key])] = results_dict_name[key]
                else:
                    layers_not_found.add(code if esm_layer is None else esm_layer['name'])
            for layer in layers.values():
                for exc in layer['exchanges']:
                    if (exc['type'] == 'biosphere' and exc['name'] in BIOSPHERE_CARBON_FLOWS
                            and _is_double_counted_uptake(exc)):
                        changes.append([layer['name'], layer['code'], exc['name'], -exc['amount'],
                                        'Removed carbon uptake'])
                        exc['amount'] = 0
                        exc['comment'] = (REMOVED_UPTAKE_COMMENT + ' ' + (exc.get('comment') or '')).strip()

        # Correction flows, added once (the dataset might already contain them if this function was run before)
        if tech in corrections_per_tech:
            if any(e.get('comment') == CORRECTION_FLOW_COMMENT for e in act['exchanges']):
                self.logger.warning(f'Correction flows for carbon balance are already in {act["name"]}: they have '
                                    f'not been added again.')
            else:
                for name, amount in corrections_per_tech[tech]:
                    act['exchanges'].append(_correction_flow(name, amount, biosphere_db, biosphere_db_name))
                    changes.append([act['name'], act['code'], name, amount, 'Correction flow'])
                if ACT_COMMENT not in (act.get('comment') or ''):
                    act['comment'] = (ACT_COMMENT + ' ' + (act.get('comment') or '')).strip()

    if len(layers_not_found) > 0:
        self.logger.warning('Foreground layers of technologies with removed carbon uptakes that are not in the ESM '
                            'results database (their uptakes, if any, remain in the background database): '
                            f'{sorted(layers_not_found)}')

    return pd.DataFrame(changes, columns=['Activity', 'Code', 'Flow', 'Amount', 'Change'])


def _is_double_counted_uptake(exc: dict) -> bool:
    """
    Carbon uptake of an LCI dataset that is double counted with the carbon inputs of the ESM (biogenic carbon or CO2
    inputs), for a biosphere flow of the carbon balance: resource-like uptakes (e.g., 'Carbon dioxide, in air'), or
    negative emissions (e.g., captured CO2 in premise DAC datasets), correction flows of the carbon balance excepted.
    The same rule is used for the ESM database and the ESM results database.
    """
    if exc['amount'] == 0:
        return False
    if any(k in exc['name'] for k in DOUBLE_COUNTED_UPTAKE_KW):
        return True
    return (exc['amount'] < 0 and not any(k in exc['name'] for k in UPTAKE_KW)
            and exc.get('comment') != CORRECTION_FLOW_COMMENT)


def _correction_flow(name: str, amount: float, biosphere_db: Database, biosphere_db_name: str) -> dict:
    """Correction flow (emission to air) of the carbon balance"""
    categories = ('air',)
    code = [i for i in biosphere_db.db_as_list if i['name'] == name and i['categories'] == categories][0]['code']
    return {
        'type': 'biosphere',
        'amount': amount,
        'name': name,
        'code': code,
        'database': biosphere_db_name,
        'input': (biosphere_db_name, code),
        'unit': 'kilogram',
        'categories': categories,
        'product': None,
        'location': None,
        'comment': CORRECTION_FLOW_COMMENT,
    }