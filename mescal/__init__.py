"""mescal."""

__all__ = (
    "__version__",
    # Add functions and variables you want exposed in `mescal.` namespace here

    # esm.py
    "ESM",
    "PathwayESM",
    "MultiRegionalESM",
    "MultiRegionalPathwayESM",

    # database.py
    "Database",
    "Dataset",

    # plot.py
    "Plot",

    # utils.py
    "random_code",
    "ecoinvent_unit_convention",
    "change_mapping_year",
    "expand_impact_category_levels",

    # change_ecoinvent.py
    "change_ecoinvent_version_mapping",
    "update_unit_conversion_file",

    # modify_inventory.py
    "change_dac_biogenic_carbon_flow",
    "change_fossil_carbon_flows_of_biofuels",
    "remove_quebec_flow_in_global_heat_market",
    "change_direct_carbon_emissions_by_factor",
    "add_carbon_dioxide_flow",
    "add_carbon_capture_to_plant",
    "adapt_rest_of_the_world_activity_based_on_other_activity",
    "change_flow_amount",
)

__version__ = "2.0.0.dev1"

from .database import Database, Dataset
from .esm import ESM, PathwayESM, MultiRegionalESM, MultiRegionalPathwayESM
from .plot import Plot
from .utils import *
from .change_ecoinvent import *
from .modify_inventory import *
