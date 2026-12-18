# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Download ACS 1-Year person files for 2019 and 2021-2023 via folktables (SI Section S10; run from repo root)."""
import sys
from folktables import ACSDataSource
STATES = ["TX", "MI", "PA", "OH", "IL", "GA", "NC", "VA", "CA", "NY", "FL", "WA", "AZ", "CO"]
for year in sys.argv[1:] or ["2019", "2021", "2022", "2023"]:
    for st in STATES:
        try:
            ACSDataSource(survey_year=year, horizon='1-Year', survey='person',
                          root_dir='./data/acs').get_data(states=[st], download=True)
            print(year, st, 'ok', flush=True)
        except Exception as e:
            print(year, st, 'FAILED', repr(e), flush=True)
