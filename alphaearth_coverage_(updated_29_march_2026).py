# -*- coding: utf-8 -*-
"""

# AlphaEarth Foundation Model — Coverage Verification Experiment
## AY25/26 FYP (Project No. A3252-251): Sample Efficiency Analysis of Deep Learning in SAR Binary Semantic Segmentation for Polar Ice Monitoring

**By** Joe Goh Guan Wei

**Supervisor:** A/P Sang-Ho Yun  

**With Guidance from:** Dr Ulloa Noel Ivan

NTU School of Electrical and Electronic Engineering

---

## Purpose

This notebook verifies whether Google's Alpha Earth foundation model (GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL) provides usable embeddings over polar regions, specifically Hudson Bay (the primary study area of this FYP).

The approach follows the official GEE dataset documentation: https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL

Note: The SATELLITE_EMBEDDING/V1/ANNUAL dataset is in development and will be constantly updated. The results shown here are accurate as of 29 March 2026.
"""

#==============================================================================
# CELL 1: Setup — Install packages and authenticate
#==============================================================================

print('Installing required packages...')
!pip install -q earthengine-api

print('Importing libraries...')
import ee
import numpy as np

# ------------------------------------------------------------------
# Authentication for Google Colab
# Use auth_mode='notebook' which opens a URL-based auth flow that
# works reliably in Colab without requiring credential propagation.
# When prompted, click the link, sign in, copy the token, paste here.
# ------------------------------------------------------------------
print('Authenticating with Google Earth Engine...')
try:
    # Try Colab-native auth first (works when Google account is already
    # signed into the Colab session)
    from google.colab import auth
    auth.authenticate_user()
    print('✓ Colab auth succeeded')
except Exception as colab_err:
    print(f'Colab auth failed ({colab_err}), falling back to notebook auth...')
    # Fallback: opens a URL — click it, sign in, paste the token
    ee.Authenticate(auth_mode='notebook')

PROJECT_ID = '(enter your project ID here)'
try:
    ee.Initialize(project=PROJECT_ID)
    test = ee.Number(1).getInfo()
    print(f'\n✓ Connected to Google Earth Engine')
    print(f'✓ Project: {PROJECT_ID}')
    print(f'✓ API connection confirmed')
except Exception as e:
    print(f'\n✗ ERROR: {e}')
    print('If this is a project/quota error, check that the Earth Engine')
    print('API is enabled for project ID in Google Cloud Console.')
    raise

#==============================================================================
# CELL 2: Helper function — per-location image retrieval
#==============================================================================

def get_image_for_point(point, year=2023):
    """
    Retrieve the Alpha Earth image tile covering a given point for a given year.

    Parameters
    ----------
    point : ee.Geometry.Point
    year  : int  (default 2023 — most recent complete year in dataset)

    Returns
    -------
    ee.Image or None
    """
    collection = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')

    image = (collection
             .filterBounds(point)
             .filterDate(f'{year}-01-01', f'{year+1}-01-01')
             .first())

    return image


def check_coverage(name, lon, lat, year=2023, buffer_m=5000, num_pixels=10):
    """
    Check whether Alpha Earth returns non-zero embeddings at a given location.

    Parameters
    ----------
    name      : str   — human-readable location name
    lon, lat  : float — longitude, latitude
    year      : int
    buffer_m  : int   — buffer radius in metres around the point
    num_pixels: int   — number of pixels to sample

    Returns
    -------
    dict with keys: name, has_data, num_samples, mean_embedding_magnitude
    """
    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(buffer_m)

    result = {
        'name': name,
        'lon': lon,
        'lat': lat,
        'year': year,
        'has_data': False,
        'num_samples': 0,
        'mean_embedding_magnitude': 0.0,
        'error': None
    }

    try:
        image = get_image_for_point(point, year)

        # Check the image is not empty
        image_info = image.getInfo()
        if image_info is None:
            result['error'] = 'No image found for this location/year'
            return result

        # Sample pixels
        sample = image.sample(
            region=region,
            scale=100,
            numPixels=num_pixels,
            seed=42,
            geometries=False
        )

        features = sample.getInfo()['features']
        result['num_samples'] = len(features)

        if len(features) == 0:
            result['error'] = 'Sample returned 0 features — no coverage at this location'
            return result

        # Extract embedding values and check they are non-zero
        band_names = [f'A{i:02d}' for i in range(64)]
        embeddings = []
        for f in features:
            props = f['properties']
            emb = [props.get(b, 0.0) for b in band_names]
            embeddings.append(emb)

        embeddings_arr = np.array(embeddings)  # (num_pixels, 64)
        magnitudes = np.linalg.norm(embeddings_arr, axis=1)  # L2 norm per pixel
        mean_mag = float(np.mean(magnitudes))

        result['mean_embedding_magnitude'] = mean_mag
        result['has_data'] = mean_mag > 0.0

        if not result['has_data']:
            result['error'] = 'All embedding values are zero — no valid data'

    except Exception as e:
        result['error'] = str(e)

    return result


print('✓ Helper functions defined')

#==============================================================================
# CELL 3: Control test — temperate location (should have data)
#
# using the provided GEE sample code point: lon=-121.8036, lat=39.0372
# This should return has_data=True before proceeding to polar tests.
# If this fails, it means that the API or dataset itself has a problem.
#==============================================================================

print('='*80)
print('CONTROL TEST: Temperate Location (Sacramento Valley, California)')
print('Expected result: has_data = True')
print('='*80)

control = check_coverage(
    name='Sacramento Valley, CA (control)',
    lon=-121.8036,
    lat=39.0372,
    year=2023
)

print(f"\nLocation : {control['name']}")
print(f"Year     : {control['year']}")
print(f"Has data : {control['has_data']}")
print(f"Samples  : {control['num_samples']}")
print(f"Mean emb magnitude : {control['mean_embedding_magnitude']:.4f}")
if control['error']:
    print(f"Error    : {control['error']}")

if control['has_data']:
    print('\n✓ CONTROL PASSED — Alpha Earth API is working correctly')
    print('  Proceeding to polar coverage tests...')
else:
    print('\n✗ CONTROL FAILED — API or dataset issue. Do not interpret polar results.')
    print(f"  Error: {control['error']}")

#==============================================================================
# CELL 4: Multi-location coverage test
#
# Tests coverage at 7 locations spanning temperate and polar regions.
# Each location gets its own filterBounds + filterDate + first() call,
# so results are independent and not confounded by tile selection.
#
# Test locations:
#   Temperate (expect data):  Sacramento CA, Paris France, Tokyo Japan
#   Polar/high-lat (key):     Hudson Bay Canada, Greenland, Antarctica, Svalbard
#==============================================================================

print('='*80)
print('COVERAGE TEST: Multi-location verification')
print('Year: 2023 (most recent complete year in dataset)')
print('='*80)

locations = [
    # Temperate controls
    {'name': 'Sacramento Valley, CA',  'lon': -121.8036, 'lat':  39.0372},
    {'name': 'Paris, France',          'lon':    2.3522, 'lat':  48.8566},
    {'name': 'Tokyo, Japan',           'lon':  139.6917, 'lat':  35.6895},
    # Polar and high-latitude test sites
    {'name': 'Hudson Bay, Canada',     'lon':  -85.4500, 'lat':  60.4500},
    {'name': 'Greenland (interior)',   'lon':  -40.0000, 'lat':  72.0000},
    {'name': 'Svalbard',               'lon':   15.0000, 'lat':  78.0000},
    {'name': 'Antarctica',             'lon':    0.0000, 'lat': -75.0000},
]

results = []
for loc in locations:
    print(f"\nTesting: {loc['name']} ({loc['lat']:.1f}°, {loc['lon']:.1f}°)")
    r = check_coverage(
        name=loc['name'],
        lon=loc['lon'],
        lat=loc['lat'],
        year=2023
    )
    results.append(r)
    status = '✓ HAS DATA' if r['has_data'] else '✗ NO DATA'
    print(f"  {status} | samples={r['num_samples']} | mean_magnitude={r['mean_embedding_magnitude']:.4f}")
    if r['error'] and not r['has_data']:
        print(f"  Reason: {r['error']}")

#==============================================================================
# CELL 5: Summary and conclusion
#==============================================================================

print('='*80)
print('SUMMARY')
print('='*80)

print(f"\n{'Location':<30} {'Lat':>7} {'Has Data':>10} {'Samples':>8} {'Mean Mag':>10}")
print('-' * 70)

temperate_results = []
polar_results = []

temperate_names = {'Sacramento Valley, CA', 'Paris, France', 'Tokyo, Japan'}

for r in results:
    flag = '✓' if r['has_data'] else '✗'
    print(f"{flag} {r['name']:<28} {r['lat']:>7.1f} {str(r['has_data']):>10} "
          f"{r['num_samples']:>8} {r['mean_embedding_magnitude']:>10.4f}")
    if r['name'] in temperate_names:
        temperate_results.append(r)
    else:
        polar_results.append(r)

print('\n' + '='*80)
print('CONCLUSION')
print('='*80)

temperate_ok = sum(1 for r in temperate_results if r['has_data'])
polar_ok     = sum(1 for r in polar_results     if r['has_data'])

print(f"\nTemperate locations with data : {temperate_ok} / {len(temperate_results)}")
print(f"Polar/high-lat locations with data: {polar_ok} / {len(polar_results)}")

if temperate_ok == len(temperate_results) and polar_ok == 0:
    print("""
FINDING: Alpha Earth (GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL) provides valid
embeddings at temperate locations but has ZERO coverage at polar and high-
latitude regions including Hudson Bay (the primary study area of this FYP),
Greenland, Svalbard, and Antarctica.

This confirms that Alpha Earth cannot be used as a source of pre-trained
features for polar ice segmentation in this project, and validates the
rationale for focusing on SAR-native supervised architectures.
""")
elif temperate_ok == len(temperate_results) and polar_ok > 0:
    print("""
FINDING: Alpha Earth provides data at some polar locations. Review individual
results above for details on which locations have coverage.
""")
elif temperate_ok < len(temperate_results):
    print("""
WARNING: One or more temperate control locations returned no data.
This may indicate an API issue, dataset availability change, or year
outside the available range. Results should not be interpreted as
evidence of polar coverage gaps until the control test passes.
""")
else:
    print('Review individual results above.')