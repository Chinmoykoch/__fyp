import requests

test_dir = r'd:\webs\fy-project\ml-model\Cloud-Cover-DeepLabV3-Model\20241027-img-test'

files = {
    'B2': ('B2.tif', open(f'{test_dir}/S2_Guwahati_20241027_B2_Blue.tif', 'rb'), 'image/tiff'),
    'B3': ('B3.tif', open(f'{test_dir}/S2_Guwahati_20241027_B3_Green.tif', 'rb'), 'image/tiff'),
    'B4': ('B4.tif', open(f'{test_dir}/S2_Guwahati_20241027_B4_Red.tif', 'rb'), 'image/tiff'),
    'B8': ('B8.tif', open(f'{test_dir}/S2_Guwahati_20241027_B8_NIR.tif', 'rb'), 'image/tiff'),
}

r = requests.post('http://localhost:5000/api/predict', files=files)
data = r.json()

print(f"Status: {r.status_code}")
print(f"Cloud Cover: {data.get('cloudCover')}%")
print(f"Irradiance: {data.get('irradiance')} W/m2")
print(f"Dimensions: {data.get('dimensions')}")
mask_b64 = data.get('maskBase64', '')
print(f"Mask base64 length: {len(mask_b64)} chars")
