import pandas as pd
from .normalization import restrict_lcia_metrics, from_str_to_tuple
from pathlib import Path


def generate_mod_file_ampl(
        self,
        impact_abbrev: pd.DataFrame,
        lcia_methods: list[str],
        specific_lcia_categories: list[str] = None,
        specific_lcia_abbrev: list[str] = None,
        assessment_type: str = 'esm',
        path: str = None,
        file_name: str = None,
        metadata: dict = None,
        energyscope_version: str = 'epfl',
) -> None:
    """
    Create an AMPL mod file containing the LCIA equations. This method has been specifically designed for the
    EnergyScope model. Currently, it supports the 'epfl' and 'core' versions of EnergyScope.

    :param impact_abbrev: dataframe containing the impact abbreviations of the LCIA method
    :param lcia_methods: LCIA methods to be used
    :param specific_lcia_categories: specific LCIA categories to be used
    :param specific_lcia_abbrev: specific LCIA abbreviations to be used
    :param assessment_type: type of assessment, can be 'esm' for the full LCA database, 'direct emissions' for the
        computation of direct emissions only, or 'territorial emissions' for territorial and abroad emissions.
        Default is 'esm'.
    :param path: path where the mod file will be saved. Default is results_path_file from the ESM class.
    :param file_name: name of the .mod file. Default is 'objectives' if assessment_type is 'esm',
        'objectives_direct' if assessment_type is 'direct emissions', and 'objectives_territorial' if assessment_type is
        'territorial emissions'.
    :param metadata: dictionary containing the metadata to be written at the beginning of the file
    :param energyscope_version: version of EnergyScope model used, can be 'epfl' or 'core'
    :return: None (writes the file)
    """

    if assessment_type == 'esm':
        metric_type = 'LCIA'
    elif assessment_type == 'direct emissions':
        metric_type = 'DIRECT'
    elif assessment_type == 'territorial emissions':
        metric_type = 'TERRITORIAL'
    else:
        raise ValueError(f"Unknown assessment type: {assessment_type}. Must be 'esm', 'territorial emissions' or 'direct emissions'.")

    if metadata is None:
        metadata = {}

    if file_name is None:
        if assessment_type == 'esm':
            file_name = 'objectives'
        elif assessment_type == 'direct emissions':
            file_name = 'objectives_direct'
        else:  # assessment_type == 'territorial emissions'
            file_name = 'objectives_territorial'

    if path is None:
        path = self.results_path_file

    impact_abbrev = from_str_to_tuple(impact_abbrev, 'Impact_category')

    impact_abbrev = restrict_lcia_metrics(
        df=impact_abbrev,
        lcia_methods=lcia_methods,
        specific_lcia_categories=specific_lcia_categories,
        specific_lcia_abbrev=specific_lcia_abbrev,
    )

    Path(path).mkdir(parents=True, exist_ok=True)  # Create the folder if it does not exist

    with open(f'{path}{file_name}.mod', 'w') as f:

        # Write metadata at the beginning of the file
        if 'lcia_method' in metadata:
            f.write(f'# LCIA method: {metadata["lcia_method"]}\n')
        f.write('\n')

        if assessment_type == 'esm':
            # Set of LCA indicators
            f.write('set INDICATORS;\n\n')

        additional_sets_param = ''
        additional_sets_var = ''
        if self.pathway:
            additional_sets_param += 'YEARS,'
            additional_sets_var += 'PHASE,'
        if self.multi_regional:
            reg_set = 'REGIONS'
            reg_idx = 'reg'
            additional_sets_param += f'{reg_set},'
            additional_sets_var += f'{reg_set},'
            rg_i = f"{reg_idx},"
            rg_f = f"{reg_idx} in {reg_set}, "
        else:
            rg_i = ''
            rg_f = ''

        # Declaring the parameters and variables
        if assessment_type in ['esm', 'territorial emissions']:
            f.write(
                f'param {metric_type.lower()}_op {{{additional_sets_param}INDICATORS,TECHNOLOGIES}} default 0;\n'
                f'param {metric_type.lower()}_constr {{{additional_sets_param}INDICATORS,TECHNOLOGIES}} default 0;\n'
                f'param {metric_type.lower()}_decom {{{additional_sets_param}INDICATORS,TECHNOLOGIES}} default 0;\n'
                f'param {metric_type.lower()}_res {{{additional_sets_param}INDICATORS,RESOURCES}} default 0;\n'
                f'param limit_{metric_type.lower()} {{INDICATORS}} default Infinity;\n'
                f'var {metric_type}_constr {{{additional_sets_var}INDICATORS,TECHNOLOGIES}};\n'
                f'var {metric_type}_decom {{{additional_sets_var}INDICATORS,TECHNOLOGIES}};\n'
                f'var {metric_type}_op {{{additional_sets_var}INDICATORS,TECHNOLOGIES}};\n'
                f'var {metric_type}_res {{{additional_sets_var}INDICATORS,RESOURCES}};\n'
                f'var Total{metric_type} {{INDICATORS}};\n\n'
            )
            if self.pathway and not self.multi_regional:
                f.write(
                    f'param limit_{metric_type.lower()}_year {{{additional_sets_param}INDICATORS}} default Infinity;\n'
                    f'var Phase{metric_type} {{{additional_sets_var}INDICATORS}};\n\n'
                )
            elif self.multi_regional and not self.pathway:
                f.write(
                    f'param limit_{metric_type.lower()}_region {{{additional_sets_param}INDICATORS}} default Infinity;\n'
                    f'var Region{metric_type} {{{additional_sets_var}INDICATORS}};\n\n'
                )
            elif self.pathway and self.multi_regional:
                f.write(
                    f'param limit_{metric_type.lower()}_year {{YEARS,INDICATORS}} default Infinity;\n'
                    f'var Phase{metric_type} {{PHASE,INDICATORS}};\n'
                    f'param limit_{metric_type.lower()}_region {{REGIONS,INDICATORS}} default Infinity;\n'
                    f'var Region{metric_type} {{REGIONS,INDICATORS}};\n'
                    f'param limit_{metric_type.lower()}_year_region {{YEARS,REGIONS,INDICATORS}} default Infinity;\n'
                    f'var PhaseRegion{metric_type} {{PHASE,REGIONS,INDICATORS}};\n\n'
                )

        elif assessment_type == 'direct emissions':
            f.write(
                f'param direct_op {{{additional_sets_param}INDICATORS,TECHNOLOGIES}} default 0;\n'
                'param limit_direct {INDICATORS} default Infinity;\n'
                f'var DIRECT_op {{{additional_sets_var}INDICATORS,TECHNOLOGIES}};\n'
                'var TotalDIRECT {INDICATORS};\n\n'
            )
            if self.pathway:
                f.write('var PhaseDIRECT {PHASE,INDICATORS};\n')
            if self.multi_regional:
                f.write('var RegionDIRECT {REGIONS,INDICATORS};\n')
            if self.pathway and not self.multi_regional:
               f.write(f'param limit_direct_year {{{additional_sets_param}INDICATORS}} default Infinity;\n\n')
            elif self.multi_regional and not self.pathway:
                f.write(f'param limit_direct_region {{{additional_sets_param}INDICATORS}} default Infinity;\n\n')
            elif self.pathway and self.multi_regional:
                f.write(
                    'var PhaseRegionDIRECT {PHASE,REGIONS,INDICATORS};\n'
                    'param limit_direct_year {YEARS,INDICATORS} default Infinity;\n'
                    'param limit_direct_region {REGIONS,INDICATORS} default Infinity;\n'
                    'param limit_direct_year_region {YEARS,REGIONS,INDICATORS} default Infinity;\n\n'
                )

        if assessment_type == 'territorial emissions':
            # Abroad emissions parameters and variables
            f.write(
                'param limit_abroad {INDICATORS} default Infinity;\n'
                f'var ABROAD_constr {{{additional_sets_var}INDICATORS,TECHNOLOGIES}};\n'
                f'var ABROAD_decom {{{additional_sets_var}INDICATORS,TECHNOLOGIES}};\n'
                f'var ABROAD_op {{{additional_sets_var}INDICATORS,TECHNOLOGIES}};\n'
                f'var ABROAD_res {{{additional_sets_var}INDICATORS,RESOURCES}};\n'
                'var TotalABROAD {INDICATORS};\n\n'
            )
            if self.pathway and not self.multi_regional:
                f.write(
                    f'param limit_abroad_year {{{additional_sets_param}INDICATORS}} default Infinity;\n'
                    f'var PhaseABROAD {{{additional_sets_var}INDICATORS}};\n\n'
                )
            elif self.multi_regional and not self.pathway:
                f.write(
                    f'param limit_abroad_region {{{additional_sets_param}INDICATORS}} default Infinity;\n'
                    f'var RegionABROAD {{{additional_sets_var}INDICATORS}};\n\n'
                )
            elif self.pathway and self.multi_regional:
                f.write(
                    f'param limit_abroad_year {{YEARS,INDICATORS}} default Infinity;\n'
                    f'var PhaseABROAD {{PHASE,INDICATORS}};\n'
                    f'param limit_abroad_region {{REGIONS,INDICATORS}} default Infinity;\n'
                    f'var RegionABROAD {{REGIONS,INDICATORS}};\n'
                    f'param limit_abroad_year_region {{YEARS,REGIONS,INDICATORS}} default Infinity;\n'
                    f'var PhaseRegionABROAD {{PHASE,REGIONS,INDICATORS}};\n\n'
                )

        if self.pathway:
            if assessment_type in ['esm', 'territorial emissions']:
                # Equation of infrastructure variables (construction and decommission impacts scaled with the installed capacity)
                f.write(
                    '# Construction\n'
                    f'subject to {metric_type.lower()}_constr_calc {{p in PHASE_WND union PHASE_UP_TO, {rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  {metric_type}_constr[p,{rg_i}id,i] =\n'
                    f'    sum {{p_inst in PHASE_WND union PHASE_UP_TO,\n'
                    f'      ys_inst in PHASE_START[p_inst],\n'
                    f'      ye_inst in PHASE_STOP[p_inst]:\n'
                    f'      years_active[i,p_inst,p] > 0}}\n'
                    f'      ({metric_type.lower()}_constr[ys_inst,{rg_i}id,i] + {metric_type.lower()}_constr[ye_inst,{rg_i}id,i]) / 2\n'
                    f'      * F_new[p_inst,{rg_i}i] * years_active[i,p_inst,p] / ((lifetime[ys_inst,{rg_i}i] + lifetime[ye_inst,{rg_i}i]) / 2);\n\n'
                )

                f.write(
                    '# Decommission\n'
                    f'subject to {metric_type.lower()}_decom_calc {{p in PHASE_WND union PHASE_UP_TO, {rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  {metric_type}_decom[p,{rg_i}id,i] =\n'
                    f'    sum {{p_inst in PHASE_WND union PHASE_UP_TO,\n'
                    f'      ys_inst in PHASE_START[p_inst],\n'
                    f'      ye_inst in PHASE_STOP[p_inst]:\n'
                    f'      years_active[i,p_inst,p] > 0}}\n'
                    f'      ({metric_type.lower()}_decom[ys_inst,{rg_i}id,i] + {metric_type.lower()}_decom[ye_inst,{rg_i}id,i]) / 2\n'
                    f'      * F_new[p_inst,{rg_i}i] * years_active[i,p_inst,p] / ((lifetime[ys_inst,{rg_i}i] + lifetime[ye_inst,{rg_i}i]) / 2);\n\n'
                )

            # Equation of operation variables (operation impacts scaled with the annual production)
            f.write(
                '# Operation\n'
                f'subject to {metric_type.lower()}_op_calc {{p in PHASE_WND union PHASE_UP_TO, y_start in PHASE_START[p], y_stop in PHASE_STOP[p], {rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                f'  {metric_type}_op[p,{rg_i}id,i] =\n'
                f'    ({metric_type.lower()}_op[y_start,{rg_i}id,i] * sum {{t in PERIODS}} (t_op[t] * F_Mult_t[y_start,{rg_i}i,t])\n'
                f'    + {metric_type.lower()}_op[y_stop,{rg_i}id,i] * sum {{t in PERIODS}} (t_op[t] * F_Mult_t[y_stop,{rg_i}i,t])) / 2\n'
                f'    * t_phase;\n\n'
            )

            if assessment_type in ['esm', 'territorial emissions']:
                # Equation of resource variables (resources impacts scaled with the annual usage)
                f.write(
                    '# Resources\n'
                    f'subject to {metric_type.lower()}_res_calc {{p in PHASE_WND union PHASE_UP_TO, y_start in PHASE_START[p], y_stop in PHASE_STOP[p], {rg_f}id in INDICATORS, r in RESOURCES}}:\n'
                    f'  {metric_type}_res[p,{rg_i}id,r] =\n'
                    f'    ({metric_type.lower()}_res[y_start,{rg_i}id,r] * sum {{t in PERIODS}} (t_op[t] * F_Mult_t[y_start,{rg_i}r,t])\n'
                    f'    + {metric_type.lower()}_res[y_stop,{rg_i}id,r] * sum {{t in PERIODS}} (t_op[t] * F_Mult_t[y_stop,{rg_i}r,t])) / 2\n'
                    f'    * t_phase;\n\n'
                )

            if assessment_type == 'territorial emissions':
                # Equations of abroad emissions
                f.write(
                    '# Abroad impacts\n'
                    f'subject to abroad_constr_calc {{p in PHASE_WND union PHASE_UP_TO, {rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  ABROAD_constr[p,{rg_i}id,i] = LCIA_constr[p,{rg_i}id,i] - TERRITORIAL_constr[p,{rg_i}id,i];\n'
                    '\n'
                    f'subject to abroad_decom_calc {{p in PHASE_WND union PHASE_UP_TO, {rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  ABROAD_decom[p,{rg_i}id,i] = LCIA_decom[p,{rg_i}id,i] - TERRITORIAL_decom[p,{rg_i}id,i];\n'
                    '\n'
                    f'subject to abroad_op_calc {{p in PHASE_WND union PHASE_UP_TO, {rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  ABROAD_op[p,{rg_i}id,i] = LCIA_op[p,{rg_i}id,i] - TERRITORIAL_op[p,{rg_i}id,i];\n'
                    '\n'
                    f'subject to abroad_res_calc {{p in PHASE_WND union PHASE_UP_TO, {rg_f}id in INDICATORS, r in RESOURCES}}:\n'
                    f'  ABROAD_res[p,{rg_i}id,r] = LCIA_res[p,{rg_i}id,r] - TERRITORIAL_res[p,{rg_i}id,r];\n\n'
                )

            # Equation defining the total impact (sum over all technologies and resources)
            if assessment_type in ['esm', 'territorial emissions']:
                if assessment_type == 'territorial emissions':
                    metric_type_list = [metric_type, 'ABROAD']
                else:
                    metric_type_list = [metric_type]
                for metric in metric_type_list:
                    f.write(
                        f'subject to phase{metric}_calc_r {{p in PHASE_WND union PHASE_UP_TO, id in INDICATORS}}:\n'
                        f'  Phase{metric}[p,id] = sum {{{rg_f}i in TECHNOLOGIES}} ({metric}_constr[p,{rg_i}id,i] + {metric}_decom[p,{rg_i}id,i]\n'
                        f'+ {metric}_op[p,{rg_i}id,i]) + sum{{{rg_f}r in RESOURCES}} ({metric}_res[p,{rg_i}id,r]);\n\n'
                        f'subject to total{metric}_calc_r {{id in INDICATORS}}:\n'
                        f'  Total{metric}[id] = sum {{p in PHASE_WND union PHASE_UP_TO}} Phase{metric}[p,id];\n\n'
                    )
                    if self.multi_regional:
                        f.write(
                            f'subject to phaseRegion{metric}_calc_r {{p in PHASE_WND union PHASE_UP_TO, {rg_f}id in INDICATORS}}:\n'
                            f'  PhaseRegion{metric}[p,{rg_i}id] = sum {{i in TECHNOLOGIES}} ({metric}_constr[p,{rg_i}id,i] + {metric}_decom[p,{rg_i}id,i] + {metric}_op[p,{rg_i}id,i])\n'
                            f'    + sum {{r in RESOURCES}} {metric}_res[p,{rg_i}id,r];\n\n'
                            f'subject to region{metric}_calc_r {{{rg_f}id in INDICATORS}}:\n'
                            f'  Region{metric}[{rg_i}id] = sum {{p in PHASE_WND union PHASE_UP_TO}} PhaseRegion{metric}[p,{rg_i}id];\n\n'
                        )
            elif assessment_type == 'direct emissions':
                f.write(
                    f'subject to phaseDIRECT_calc_r {{p in PHASE_WND union PHASE_UP_TO, id in INDICATORS}}:\n'
                    f'  PhaseDIRECT[p,id] = sum {{{rg_f}i in TECHNOLOGIES}} DIRECT_op[p,{rg_i}id,i];\n\n'
                    'subject to totalDIRECT_calc_r {id in INDICATORS}:\n'
                    '  TotalDIRECT[id] = sum {p in PHASE_WND union PHASE_UP_TO} PhaseDIRECT[p,id];\n\n'
                )
                if self.multi_regional:
                    f.write(
                        f'subject to phaseRegionDIRECT_calc_r {{p in PHASE_WND union PHASE_UP_TO, {rg_f}id in INDICATORS}}:\n'
                        f'  PhaseRegionDIRECT[p,{rg_i}id] = sum {{i in TECHNOLOGIES}} DIRECT_op[p,{rg_i}id,i];\n\n'
                        f'subject to regionDIRECT_calc_r {{{rg_f}id in INDICATORS}}:\n'
                        f'  RegionDIRECT[{rg_i}id] = sum {{p in PHASE_WND union PHASE_UP_TO}} PhaseRegionDIRECT[p,{rg_i}id];\n\n'
                    )

            # Equation putting a limit to the total impact
            if assessment_type == 'territorial emissions':
                metric_type_list = [metric_type, 'ABROAD']
            else:
                metric_type_list = [metric_type]
            for metric in metric_type_list:
                f.write(
                    f'subject to phase{metric}_limit {{p in PHASE_WND union PHASE_UP_TO, id in INDICATORS, y_start in PHASE_START[p], y_stop in PHASE_STOP[p]}}:\n'
                    f'  Phase{metric}[p,id] <= t_phase * (limit_{metric.lower()}_year[y_start,id] + limit_{metric.lower()}_year[y_stop,id]) / 2;\n\n'
                    f'subject to total{metric}_limit {{id in INDICATORS}}:\n'
                    f'  Total{metric}[id] <= limit_{metric.lower()}[id];\n\n'
                )
                if self.multi_regional:
                    f.write(
                        f'subject to phaseRegion{metric}_limit {{p in PHASE_WND union PHASE_UP_TO, {rg_f}id in INDICATORS, y_start in PHASE_START[p], y_stop in PHASE_STOP[p]}}:\n'
                        f'  PhaseRegion{metric}[p,{rg_i}id] <= t_phase * (limit_{metric.lower()}_year_region[y_start,{rg_i}id] + limit_{metric.lower()}_year_region[y_stop,{rg_i}id]) / 2;\n\n'
                        f'subject to region{metric}_limit {{{rg_f}id in INDICATORS}}:\n'
                        f'  Region{metric}[{rg_i}id] <= limit_{metric.lower()}_region[{rg_i}id];\n\n'
                    )

                # Declaring the total amount variables
                for abbrev in list(impact_abbrev.Abbrev):
                    f.write(
                        f'var Total{metric}_{abbrev};\n'
                        f'subject to {metric}_{abbrev}_cal:\n'
                        f"  Total{metric}_{abbrev} = Total{metric}['{abbrev}'] + TotalTransitionCost*1e-6;\n\n"
                    )
        else:  # snapshot
            if assessment_type in ['esm', 'territorial emissions']:
                # Equation of infrastructure variables (construction and decommission impacts scaled with the installed capacity)
                if energyscope_version == 'epfl':
                    f.write(
                        '# Construction\n'
                        f'subject to {metric_type.lower()}_constr_calc {{{rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                        f'  {metric_type}_constr[{rg_i}id,i] = {metric_type.lower()}_constr[{rg_i}id,i] * F_Mult[{rg_i}i] / lifetime[{rg_i}i];\n\n'
                    )

                    f.write(
                        '# Decommission\n'
                        f'subject to {metric_type.lower()}_decom_calc {{{rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                        f'  {metric_type}_decom[{rg_i}id,i] = {metric_type.lower()}_decom[{rg_i}id,i] * F_Mult[{rg_i}i] / lifetime[{rg_i}i];\n\n'
                    )

                elif energyscope_version == 'core':
                    f.write(
                        '# Construction\n'
                        f'subject to {metric_type.lower()}_constr_calc {{{rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                        f'  {metric_type}_constr[{rg_i}id,i] = {metric_type.lower()}_constr[{rg_i}id,i] * F[{rg_i}i] / lifetime[{rg_i}i];\n\n'
                    )

                    f.write(
                        '# Decommission\n'
                        f'subject to {metric_type.lower()}_decom_calc {{{rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                        f'  {metric_type}_decom[{rg_i}id,i] = {metric_type.lower()}_decom[{rg_i}id,i] * F[{rg_i}i] / lifetime[{rg_i}i];\n\n'
                    )

                else:
                    raise ValueError(f"Unknown energyscope_version: {energyscope_version}. Only 'epfl' and 'core' are "
                                     f"supported.")

            # Equation of operation variables (operation impacts scaled with the annual production)
            if energyscope_version == 'epfl':
                f.write(
                    '# Operation\n'
                    f'subject to {metric_type.lower()}_op_calc {{{rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  {metric_type}_op[{rg_i}id,i] = {metric_type.lower()}_op[{rg_i}id,i] * sum {{t in PERIODS}} (t_op[t] * F_Mult_t[{rg_i}i,t]);\n\n'
                )

            elif energyscope_version == 'core':
                f.write(
                    '# Operation\n'
                    f'subject to {metric_type.lower()}_op_calc {{{rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  {metric_type}_op[{rg_i}id,i] = {metric_type.lower()}_op[{rg_i}id,i] * sum {{t in PERIODS, h in HOUR_OF_PERIOD [t], '
                    f'td in TYPICAL_DAY_OF_PERIOD [t]}} (t_op[h,td] * F_t[{rg_i}i,h,td]);\n\n'
                )

            else:
                raise ValueError(f"Unknown energyscope_version: {energyscope_version}. Only 'epfl' and 'core' are "
                                 f"supported.")

            if assessment_type in ['esm', 'territorial emissions']:
                # Equation of resource variables (resources impacts scaled with the annual usage)
                if energyscope_version == 'epfl':
                    f.write(
                        '# Resources\n'
                        f'subject to {metric_type.lower()}_res_calc {{{rg_f}id in INDICATORS, r in RESOURCES}}:\n'
                        f'  {metric_type}_res[{rg_i}id,r] = {metric_type.lower()}_res[{rg_i}id,r] * sum {{t in PERIODS}} (t_op[t] * F_Mult_t[{rg_i}r,t]);\n\n'
                    )

                elif energyscope_version == 'core':
                    f.write(
                        '# Resources\n'
                        f'subject to {metric_type.lower()}_res_calc {{{rg_f}id in INDICATORS, r in RESOURCES}}:\n'
                        f'  {metric_type}_res[{rg_i}id,r] = {metric_type.lower()}_res[{rg_i}id,r] * sum {{t in PERIODS, h in HOUR_OF_PERIOD [t], '
                        f'td in TYPICAL_DAY_OF_PERIOD [t]}} (t_op[h,td] * F_t[{rg_i}r,h,td]);\n\n'
                    )

                else:
                    raise ValueError(f"Unknown energyscope_version: {energyscope_version}. Only 'epfl' and 'core' are "
                                     f"supported.")

            if assessment_type == 'territorial emissions':
                # Equations of abroad emissions
                f.write(
                    '# Abroad impacts\n'
                    f'subject to abroad_constr_calc {{{rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  ABROAD_constr[{rg_i}id,i] = LCIA_constr[{rg_i}id,i] - TERRITORIAL_constr[{rg_i}id,i];\n'
                    '\n'
                    f'subject to abroad_decom_calc {{{rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  ABROAD_decom[{rg_i}id,i] = LCIA_decom[{rg_i}id,i] - TERRITORIAL_decom[{rg_i}id,i];\n'
                    '\n'
                    f'subject to abroad_op_calc {{{rg_f}id in INDICATORS, i in TECHNOLOGIES}}:\n'
                    f'  ABROAD_op[{rg_i}id,i] = LCIA_op[{rg_i}id,i] - TERRITORIAL_op[{rg_i}id,i];\n'
                    '\n'
                    f'subject to abroad_res_calc {{{rg_f}id in INDICATORS, r in RESOURCES}}:\n'
                    f'  ABROAD_res[{rg_i}id,r] = LCIA_res[{rg_i}id,r] - TERRITORIAL_res[{rg_i}id,r];\n\n'
                )

            # Equation defining the total impact (sum over all technologies and resources)
            if assessment_type in ['esm', 'territorial emissions']:
                if assessment_type == 'territorial emissions':
                    metric_type_list = [metric_type, 'ABROAD']
                else:
                    metric_type_list = [metric_type]
                for metric in metric_type_list:
                    f.write(
                        f'subject to total{metric}_calc_r {{id in INDICATORS}}:\n'
                        f'  Total{metric}[id] = sum {{{rg_f}i in TECHNOLOGIES}} ({metric}_constr[{rg_i}id,i] + {metric}_decom[{rg_i}id,i] '
                        f'+ {metric}_op[{rg_i}id,i]) + sum{{{rg_f}r in RESOURCES}} ({metric}_res[{rg_i}id,r]);\n\n'
                    )
                    if self.multi_regional:
                        f.write(
                            f'subject to region{metric}_calc_r {{{rg_f}id in INDICATORS}}:\n'
                            f'  Region{metric}[{rg_i}id] = sum {{i in TECHNOLOGIES}} ({metric}_constr[{rg_i}id,i] + {metric}_decom[{rg_i}id,i] '
                            f'+ {metric}_op[{rg_i}id,i]) + sum{{r in RESOURCES}} ({metric}_res[{rg_i}id,r]);\n\n'
                        )

            elif assessment_type == 'direct emissions':
                f.write(
                    'subject to totalDIRECT_calc_r {id in INDICATORS}:\n'
                    f'  TotalDIRECT[id] = sum {{{rg_f}i in TECHNOLOGIES}} DIRECT_op[{rg_i}id,i];\n\n'
                )
                if self.multi_regional:
                    f.write(
                        f'subject to regionDIRECT_calc_r {{{rg_f}id in INDICATORS}}:\n'
                        f'  RegionDIRECT[{rg_i}id] = sum {{i in TECHNOLOGIES}} DIRECT_op[{rg_i}id,i];\n\n'
                    )

            # Equation putting a limit to the total impact
            if assessment_type == 'territorial emissions':
                metric_type_list = [metric_type, 'ABROAD']
            else:
                metric_type_list = [metric_type]
            for metric in metric_type_list:
                f.write(
                    f'subject to total{metric}_limit {{id in INDICATORS}}:\n'
                    f'  Total{metric}[id] <= limit_{metric.lower()}[id];\n\n'
                )
                if self.multi_regional:
                    f.write(
                        f'subject to region{metric}_limit {{{rg_f}id in INDICATORS}}:\n'
                        f'  Region{metric}[{rg_i}id] <= limit_{metric.lower()}_region[{rg_i}id];\n\n'
                    )

                # Declaring the total amount variables
                for abbrev in list(impact_abbrev.Abbrev):
                    f.write(
                        f'var Total{metric}_{abbrev};\n'
                        f'subject to {metric}_{abbrev}_cal:\n'
                        f"  Total{metric}_{abbrev} = Total{metric}['{abbrev}'] + TotalCost*1e-6;\n\n"
                    )