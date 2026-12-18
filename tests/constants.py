"""Testing constants"""

BIOSPHERE_DB_NAME = "ecoinvent-3.9.1-biosphere"
IMAGE_DB_NAME = "ecoinvent_cutoff_3.9.1_image_SSP2-Base_2050"
ECOINVENT_DB_NAME = "ecoinvent-3.9.1-cutoff"
# premise >= 2.4.7 actually produces a db name with the following equivalent name
# "ei_cutoff_3.9_image_SSP2-M_2050 2026-12-03"
# When generating a testing project use:
#
# import premise as pr
# ndb = pr.NewDatabase(
# scenarios=[{"model": "image", "pathway": "SSP2-M", "year": 2050}],
# source_db="ecoinvent-3.9.1-cutoff",
# source_version="3.9.1",
# key="",
# system_model="cutoff",
# biosphere_name="ecoinvent-3.9.1-biosphere"
# )

# And to keep the tests compatible, write the db with the expected IMAGE_DB_NAME with:
# ndb.update()
# ndb.write_db_to_brightway(
# name="ecoinvent_cutoff_3.9.1_image_SSP2-Base_2050"
# )
