import bw2data as bd
import pandas as pd
import pytest

import mescal.database
from mescal.filesystem_constants import BW_PROJECT_NAME
from tests.constants import BIOSPHERE_DB_NAME, IMAGE_DB_NAME, ECOINVENT_DB_NAME

dummy_ds = {
    "name": "dummy activity",
    "reference product": "dummy product",
    "unit": "kg",
    "location": "GLO",
    "database": "dummy database",
    "code": "00000",
    "exchanges": [
        {
            "name": "A",
            "amount": 1,
            "unit": "kg",
            "type": "production",
            "location": "GLO",
            "code": "00A",
        },
        {
            "name": "B",
            "amount": 2,
            "unit": "kg",
            "type": "technosphere",
            "location": "GLO",
            "code": "00B",
        },
        {
            "name": "C",
            "amount": 3,
            "unit": "kg",
            "type": "biosphere",
            "location": "GLO",
            "categories": ("C",),
            "code": "00C",
        },
        {
            "name": "D",
            "amount": 4,
            "unit": "kg",
            "type": "biosphere",
            "location": "GLO",
            "categories": ("D",),
            "code": "00D",
        },
    ],
}

dummy_esm_db = [
    {
        "name": "TRAIN_FREIGHT_H2_LOC, Construction",
        "reference product": "hydrogen-fuelled locomotive",
        "location": "RER",
        "database": "dummy_esm_db",
        "unit": "unit",
        "code": "00005",
        "exchanges": [
            {
                "name": "TRAIN_FREIGHT_H2_LOC, Construction",
                "product": "hydrogen-fuelled",
                "location": "RER",
                "database": "dummy_esm_db",
                "type": "production",
                "amount": 1,
                "unit": "unit",
                "code": "00005",
            },
            {
                "name": "locomotive production",
                "product": "locomotive",
                "location": "RER",
                "database": ECOINVENT_DB_NAME,
                "type": "technosphere",
                "amount": 1,
                "unit": "unit",
                "code": "54c4d94036d1e4d8e930bbe55332f066",
            },
        ],
    },
    {
        "name": "TRAIN_FREIGHT_DIESEL_LOC, Construction",
        "reference product": "locomotive",
        "location": "RER",
        "database": "dummy_esm_db",
        "unit": "unit",
        "code": "00001",
        "exchanges": [
            {
                "name": "TRAIN_FREIGHT_DIESEL_LOC, Construction",
                "product": "locomotive",
                "location": "RER",
                "database": "dummy_esm_db",
                "type": "production",
                "amount": 1,
                "unit": "unit",
                "code": "00001",
            },
            {
                "name": "locomotive production",
                "product": "locomotive",
                "location": "RER",
                "database": ECOINVENT_DB_NAME,
                "type": "technosphere",
                "amount": 1,
                "unit": "unit",
                "code": "54c4d94036d1e4d8e930bbe55332f066",
            },
        ],
    },
    {
        "name": "TRAIN_FREIGHT_DIESEL_WAG, Construction",
        "reference product": "goods wagon",
        "location": "RER",
        "database": "dummy_esm_db",
        "unit": "unit",
        "code": "00002",
        "exchanges": [
            {
                "name": "TRAIN_FREIGHT_DIESEL_WAG, Construction",
                "product": "goods wagon",
                "location": "RER",
                "database": "dummy_esm_db",
                "type": "production",
                "amount": 1,
                "unit": "unit",
                "code": "00002",
            },
            {
                "name": "goods wagon production",
                "product": "goods wagon",
                "location": "RER",
                "database": ECOINVENT_DB_NAME,
                "type": "technosphere",
                "amount": 1,
                "unit": "unit",
                "code": "4b775f75ed40167082fd41f85e19e978",
            },
        ],
    },
]

dummy_esm_db_2 = [
    {
        "name": "DAC_LT, Operation",
        "reference product": "carbon dioxide, captured from atmosphere",
        "location": "GLO",
        "database": "dummy_esm_db_dac",
        "unit": "kilogram",
        "code": "00003",
        "exchanges": [
            {
                "name": "DAC_LT, Operation",
                "product": "carbon dioxide, captured from atmosphere",
                "location": "GLO",
                "database": "dummy_esm_db_dac",
                "type": "production",
                "amount": 1,
                "unit": "kg",
                "code": "00003",
            },
            {
                "name": "heat production, natural gas, at industrial furnace >100kW",
                "product": "heat, district or industrial, natural gas",
                "location": "RoW",
                "database": ECOINVENT_DB_NAME,
                "type": "technosphere",
                "amount": 5.4,
                "unit": "megajoule",
                "code": "586243df1b3c97d5fea56c408f3fcdef",
                "input": (ECOINVENT_DB_NAME, "586243df1b3c97d5fea56c408f3fcdef"),
            },
            {
                "name": "Carbon dioxide, non-fossil",
                "categories": ("natural resource", "in air"),
                "database": BIOSPHERE_DB_NAME,
                "input": (BIOSPHERE_DB_NAME, "eba59fd6-f37e-41dc-9ca3-c7ea22d602c7"),
                "amount": 1,
                "type": "biosphere",
                "unit": "kilogram",
            },
        ],
    },
    {
        "name": "CAR_BIODIESEL, Operation",
        "reference product": "transport, passenger car",
        "location": "GLO",
        "database": "dummy_esm_db_dac",
        "unit": "kilometer",
        "code": "00004",
        "exchanges": [
            {
                "name": "CAR_BIODIESEL, Operation",
                "product": "transport, passenger car",
                "location": "GLO",
                "database": "dummy_esm_db_dac",
                "type": "production",
                "amount": 1,
                "unit": "km",
                "code": "00004",
            },
            {
                "name": "market for passenger car, diesel",
                "product": "passenger car, diesel",
                "location": "GLO",
                "database": ECOINVENT_DB_NAME,
                "type": "technosphere",
                "amount": 5e-6,
                "unit": "unit",
                "code": "94ce79023f7075e5579a8e2984d5059e",
                "input": (ECOINVENT_DB_NAME, "94ce79023f7075e5579a8e2984d5059e"),
            },
            {
                "name": "Carbon dioxide, fossil",
                "categories": ("air",),
                "database": BIOSPHERE_DB_NAME,
                "input": (BIOSPHERE_DB_NAME, "349b29d1-3e58-4c66-98b9-9d1a076efd2e"),
                "amount": 0.20,
                "type": "biosphere",
                "unit": "kilogram",
            },
            {
                "name": "Carbon dioxide, fossil",
                "categories": ("air", "urban air close to ground"),
                "database": BIOSPHERE_DB_NAME,
                "input": (BIOSPHERE_DB_NAME, "f9749677-9c9f-4678-ab55-c607dfdc2cb9"),
                "amount": 0.30,
                "type": "biosphere",
                "unit": "kilogram",
            },
            {
                "name": "Carbon monoxide, fossil",
                "categories": ("air",),
                "database": BIOSPHERE_DB_NAME,
                "input": (BIOSPHERE_DB_NAME, "ba2f3f82-c93a-47a5-822a-37ec97495275"),
                "amount": 0.10,
                "type": "biosphere",
                "unit": "kilogram",
            },
        ],
    },
]

mapping = [
    [
        "Tech 1",
        "Operation",
        "carbon dioxide, captured from atmosphere",
        "DAC_LT, Operation",
        "GLO",
        "dummy_esm_db_dac",
    ],
    [
        "Tech 2",
        "Operation",
        "transport, passenger car",
        "CAR_BIODIESEL, Operation",
        "GLO",
        "dummy_esm_db_dac",
    ],
    [
        "Tech 3",
        "Construction",
        "locomotive",
        "TRAIN_FREIGHT_DIESEL_LOC, Construction",
        "RER",
        "dummy_esm_db",
    ],
    [
        "Tech 4",
        "Construction",
        "hydrogen-fuelled locomotive",
        "TRAIN_FREIGHT_H2_LOC, Construction",
        "RER",
        "dummy_esm_db",
    ],
]

mapping_new_product_to_CPC = [
    ["hydrogen-fuelled locomotive", "0001: Locomotives", "equals", "Product", True],
    ["locomotive", "0001: Locomotives", "equals", "Product", True],
    ["goods wagon", "0002: Wagons", "equals", "Product", False],
]

mapping = pd.DataFrame(
    data=mapping,
    columns=["Name", "Type", "Product", "Activity", "Location", "Database"],
)
mapping_new_product_to_CPC = pd.DataFrame(
    data=mapping_new_product_to_CPC,
    columns=["Name", "CPC", "Search type", "Where", "Overwrite existing"],
)


@pytest.mark.tags("requires_ecoinvent")
def test_database():
    bd.projects.set_current(BW_PROJECT_NAME)
    db_names = [ECOINVENT_DB_NAME, IMAGE_DB_NAME]

    multiple_dbs = mescal.database.Database(db_names=db_names)
    # as of premise 2.4.7, the IMAGE SSP2 Base model is actuall IMAGE SSP2 M
    # the len of the premise create db is 33710
    # We use below  a dynamic approach, but this might be wrong
    assert len(multiple_dbs.db_as_list) == len(bd.Database(db_names[0])) + len(
        bd.Database(db_names[1])
    )
    assert set([x["database"] for x in multiple_dbs.db_as_list]) == {
        ECOINVENT_DB_NAME,
        IMAGE_DB_NAME,
    }

    new_db = mescal.database.Database(db_as_list=dummy_esm_db + dummy_esm_db_2)
    new_db.relink(  # test the relink method
        name_database_unlink=ECOINVENT_DB_NAME,
        database_relink_as_list=mescal.database.Database(IMAGE_DB_NAME).db_as_list,
        name_new_db="new_dummy_esm_db",  # testing the change_name method
        # The db of premise generated with premise > 2.4.7 does not keep the exact same code 
        # from the original ecoinvent db, so we test here by "name" and not by "code"
        based_on = "name",
        write=True,  # testing the write_to_brightway method
    )

    new_db = mescal.database.Database(db_names="new_dummy_esm_db")
    assert len(new_db.db_as_list) == 5
    assert new_db.db_as_list[0]["database"] == "new_dummy_esm_db"
    dependencies = new_db.dependencies()
    assert ECOINVENT_DB_NAME not in dependencies
    assert IMAGE_DB_NAME in dependencies


@pytest.mark.tags("workflow")
def test_CPC():
    db = mescal.database.Database(db_as_list=dummy_esm_db)
    db.add_CPC_categories(
        mapping_new_products_to_CPC=mapping_new_product_to_CPC,
        overwrite_existing_CPC=True,
    )
    for ds in db.db_as_list:
        if (
            ds["name"] == "TRAIN_FREIGHT_H2_LOC, Construction"
        ):  # new product, CPC should be added
            assert dict(ds["classifications"])["CPC"] == "0001: Locomotives"
        elif (
            ds["name"] == "TRAIN_FREIGHT_DIESEL_LOC, Construction"
        ):  # existing product, but CPC should be overwritten
            assert dict(ds["classifications"])["CPC"] == "0001: Locomotives"
        else:  # "TRAIN_FREIGHT_DIESEL_WAG, Construction" existing product and CPC should not be overwritten
            assert (
                dict(ds["classifications"])["CPC"]
                == "49533: Railway or tramway goods vans and wagons, not self-propelled"
            )


@pytest.mark.tags("requires_ecoinvent")
def test_complementary_database():
    bd.projects.set_current(BW_PROJECT_NAME)
    db = mescal.database.Database(db_as_list=dummy_esm_db)
    db.write_to_brightway("dummy_esm_db")
    db2 = mescal.database.Database(db_as_list=dummy_esm_db_2)
    db2.write_to_brightway("dummy_esm_db_dac")

    main_db = mescal.database.Database(db_names=ECOINVENT_DB_NAME)
    main_db.create_complementary_database(
        df_mapping=mapping,
        main_db_name=ECOINVENT_DB_NAME,
        complement_db_name="dummy_complement_db",
    )

    complement_db = mescal.database.Database(db_names="dummy_complement_db")
    assert len(complement_db.db_as_list) == 4
    assert complement_db.db_as_list[0]["database"] == "dummy_complement_db"
    assert set([i["name"] for i in complement_db.db_as_list]) == {
        "DAC_LT, Operation",
        "CAR_BIODIESEL, Operation",
        "TRAIN_FREIGHT_DIESEL_LOC, Construction",
        "TRAIN_FREIGHT_H2_LOC, Construction",
    }


@pytest.mark.tags("workflow")
def test_dataset():
    ds = mescal.database.Dataset(dummy_ds)
    assert len(ds.get_technosphere_flows()) == 1
    assert ds.get_technosphere_flows()[0]["name"] == "B"
    assert len(ds.get_biosphere_flows()) == 2


@pytest.mark.tags("workflow")
def test_add_sub_databases():
    db1 = mescal.database.Database(db_as_list=dummy_esm_db)
    db2 = mescal.database.Database(db_as_list=dummy_esm_db_2)
    db = db1 + db2
    assert len(db) == 5

    db = db - db2
    assert len(db) == 3
    for act in db1.db_as_list:
        assert act in db.db_as_list
