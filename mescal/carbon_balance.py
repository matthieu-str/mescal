import pandas as pd
from .database import Database
from pathlib import Path

def _solve_carbon_balance(
        self,
        write_carbon_balance_report: bool = True,
        return_carbon_balance_report: bool = False,
) -> pd.DataFrame | None:
    """
    This method aims to correct the potential carbon imbalances occurring during the ESM-LCA coupling. The balance is
    evaluated between the input and output flows contained in the model file, associated with carbon content values
    given in the carbon_content file, and the direct carbon emissions (CO2, CO, and CH4). When an imbalance is detected,
    a CO2 flow is added (positive or negative) to correct it. As a safeguard, cumulated carbon emissions should stay
    positive.

    :return: a pandas dataframe summarizing the CO2 correction flows that have been added to LCI datasets.
    """
    # Store frequently accessed instance variables in local variables inside a method if they don't need to be modified
    mapping = self.mapping
    unit_conversion = self.unit_conversion
    if self.df_activities_subject_to_double_counting is None:
        self.df_activities_subject_to_double_counting = pd.read_csv(f"{self.results_path_file}activities_subject_to_double_counting.csv")
    activities_subject_to_double_counting = self.df_activities_subject_to_double_counting
    esm_db = self.esm_db
    model = self.model
    carbon_content = self.carbon_content
    biosphere_db_name = self.biosphere_db_name
    if self.biosphere_db is None:
        self.biosphere_db = Database(biosphere_db_name)
    biosphere_db = self.biosphere_db
    df_tech_specifics = self.tech_specifics

    no_carbon_balance_list = list(df_tech_specifics[df_tech_specifics.Specifics == 'No carbon balance'].Name)

    carbon_emission_flows = [  # we only consider carbon emissions from CO2, CO, and CH4
        'Carbon dioxide, fossil',
        'Carbon dioxide, biogenic',
        'Carbon monoxide, fossil',
        'Carbon monoxide, biogenic',
        'Methane, fossil',
        'Methane, biogenic',
    ]

    carbon_emissions_dict = {}
    for tech in mapping[mapping.Type == 'Operation'].Name.unique():
        carbon_emissions_dict[tech] = {f: 0 for f in carbon_emission_flows}  # Initializing the dict of carbon emissions

        # Emissions in LCA datasets are per FU
        # We need the factor to convert them per ESM out unit
        unit_conversion_factor = unit_conversion[
            (unit_conversion['Name'] == tech)
            & (unit_conversion['Type'] == 'Operation')
        ]['Value'].iloc[0]

        foreground = activities_subject_to_double_counting[activities_subject_to_double_counting['Name'] == tech][['Activity code', 'Amount']]

        # The first layer of the activity might be missing from the previous list, for instance, in case of market dataset.
        # This layer should in principle not contain carbon emissions, except for correction flows.
        # Therefore, we add it if it is missing from the list.
        tech_own_code = {'Activity code': [i['code'] for i in esm_db.db_as_list if i['name'] == f'{tech}, Operation'][0], 'Amount': 1.0}
        exists = (foreground[list(tech_own_code)] == pd.Series(tech_own_code)).all(axis=1).any()
        if not exists:
            foreground = pd.concat([foreground, pd.DataFrame([tech_own_code])], ignore_index=True)

        for (code, layer_amount) in foreground.itertuples(index=False, name=None):
            act = [i for i in esm_db.db_as_list if i['code'] == code][0]

            # Every carbon emission is categorized between CO2, CO, and CH4
            # And between fossil and biogenic carbon
            for exc in [i for i in act['exchanges'] if i['type'] == 'biosphere']:
                if exc['name'] in [
                    'Carbon dioxide, fossil',
                ]:
                    c_category = 'Carbon dioxide, fossil'
                elif exc['name'] in [
                    'Carbon dioxide, non-fossil',
                    'Carbon dioxide, non-fossil, resource correction',
                    'Carbon dioxide, to soil or biomass stock',
                    'Carbon dioxide, from soil or biomass stock',
                    'Carbon dioxide, in air',
                ]:
                    c_category = 'Carbon dioxide, biogenic'
                elif exc['name'] in ['Carbon monoxide, fossil']:
                    c_category = 'Carbon monoxide, fossil'
                elif exc['name'] in [
                    'Carbon monoxide, non-fossil',
                    'Carbon monoxide, from soil or biomass stock',
                ]:
                    c_category = 'Carbon monoxide, biogenic'
                elif exc['name'] in ['Methane, fossil']:
                    c_category = 'Methane, fossil'
                elif exc['name'] in [
                    'Methane, non-fossil',
                    'Methane, from soil or biomass stock',
                ]:
                    c_category = 'Methane, biogenic'
                else:
                    continue

                uptake_kw = ('in air', 'resource correction', 'to soil or biomass stock')
                if any(k in exc['name'] for k in uptake_kw):
                    amount = -1 * layer_amount * exc['amount']  # those are carbon uptakes (i.e., carbon inputs)
                else:
                    amount = layer_amount * exc['amount']

                carbon_emissions_dict[tech][c_category] += amount * unit_conversion_factor

    carbon_emissions_df = pd.DataFrame(
        [(name, flow, value)
         for name, flows in carbon_emissions_dict.items()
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

    carbon_balance['C'] = carbon_balance['Amount'] * carbon_balance['carbon_content']
    carbon_balance = _split_both_flows(carbon_balance, carbon_emission_flows)

    flow = carbon_balance['Flow']
    carbon_balance_grouped = carbon_balance.groupby(['Name', 'Type'])['C'].agg(
        C_net='sum',
        C_out=lambda s: s[s > 0].sum(),
        C_out_emissions=lambda s: s[(s > 0) & (flow.loc[s.index].isin(carbon_emission_flows))].sum(),
        C_out_CO2_emissions=lambda s: s[(s > 0) & (flow.loc[s.index].str.contains('Carbon dioxide'))].sum(),
        C_out_products=lambda s: s[(s > 0) & (~flow.loc[s.index].isin(carbon_emission_flows))].sum(),
        C_in=lambda s: s[s < 0].sum(),
    ).reset_index()
    carbon_balance_grouped = carbon_balance_grouped[
        carbon_balance_grouped['C_net'].abs() > 1e-9 * carbon_balance_grouped['C_in'].abs()]  # numerical tolerance

    carbon_balance_grouped['C_net_wo_emissions'] = carbon_balance_grouped['C_in'] + carbon_balance_grouped['C_out_products']
    carbon_balance_without_direct_emissions = carbon_balance_grouped.groupby('Name')['C_net_wo_emissions'].sum().reset_index()
    carbon_balance_without_direct_emissions = carbon_balance_without_direct_emissions[
        carbon_balance_without_direct_emissions['C_net_wo_emissions'] > 0]

    positive_imbalance_technos = carbon_balance_without_direct_emissions[
        ~carbon_balance_without_direct_emissions.Name.isin(no_carbon_balance_list)
    ].set_index('Name').to_dict()['C_net_wo_emissions']
    if positive_imbalance_technos:
        self.logger.warning(f"Technologies with a positive carbon imbalance (i.e., more carbon in outputs than inputs). "
                            f"Direct carbon emissions for these technologies will be set to zero: {positive_imbalance_technos}")

    # Adding a correction CO2 emission factor in the datasets that present an imbalance
    carbon_balance_report = []

    for row in carbon_balance_grouped.itertuples(index=False):

        act = [i for i in esm_db.db_as_list if i['name'] == f'{row.Name}, Operation'][0]
        unit_conversion_factor = unit_conversion[
            (unit_conversion['Name'] == row.Name)
            & (unit_conversion['Type'] == 'Operation')
        ]['Value'].iloc[0]

        if row.Name in no_carbon_balance_list:
            c_amount = 0
            comment = 'Exception list (tech_specifics file).'
        elif row.C_in == 0:
            # when no carbon input is detected, we do not remove the existing emissions, as they probably come from
            # legitimate sources that are not captured by the ESM, such as leaks or emissions of flooded soil.
            c_amount = 0
            comment = 'No carbon input detected. As a safeguard, we do not remove the existing emissions.'
        elif row.Name in positive_imbalance_technos.keys():
            c_amount = row.C_out_emissions  # only set emissions to zero
            comment = 'More carbon in outputs than inputs, the limit of the CO2 correction factor is set to existing emissions.'
        else:
            c_amount = row.C_net  # solving carbon balance
            comment = ''

        if c_amount > row.C_out_CO2_emissions:
            c_amount = row.C_out_CO2_emissions
            comment += ' CO2 correction factor limited to existing CO2 emissions.'

        amount = -1 * c_amount * ((12 + 2 * 16) / 12) / unit_conversion_factor

        if amount != 0:
            if row.Type == 'Fossil':
                name = 'Carbon dioxide, fossil'
            else:  # row.Type == 'Biogenic'
                name = 'Carbon dioxide, non-fossil'

            categories = ('air',)
            code = [i for i in biosphere_db.db_as_list if i['name'] == name and i['categories'] == categories][0]['code']

            act['exchanges'].append({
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
                'comment': 'Correction flow added for carbon balance',
            })

            act['comment'] = (f'A correction flow of CO2 has been added for carbon balance ({round(amount, 3)}). '
                              + act.get('comment', ''))

        carbon_balance_report.append([
            row.Name,
            row.Type,
            row.C_net,
            row.C_in,
            row.C_out,
            row.C_out_emissions,
            row.C_out_products,
            100 * abs(row.C_net / row.C_in) if row.C_in != 0 else None,
            unit_conversion_factor,
            amount,
            comment,
        ])

    carbon_balance_report = pd.DataFrame(data=carbon_balance_report, columns=[
        'Name',
        'Carbon type',
        'Net carbon (kg C / ESM output unit)',
        'Carbon in (kg C / ESM output unit)',
        'Carbon out (kg C / ESM output unit)',
        'Carbon out (emissions only) (kg C / ESM output unit)',
        'Carbon out (products only) (kg C / ESM output unit)',
        '| Net carbon / Carbon in | (%)',
        'Unit conversion factor (LCA output unit / ESM output unit)',
        'CO2 correction flow (kg CO2 / LCA  output unit)',
        'Comment',
    ])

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