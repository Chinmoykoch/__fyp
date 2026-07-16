const ee = require('@google/earthengine');
const privateKey = require('../server-credential/melodic-scarab-449316-q1-9b3b8126512a.json');
const fs = require('fs');

ee.data.authenticateViaPrivateKey(privateKey, () => {
  ee.initialize(null, null, () => {
    const geometry = {"type": "Polygon", "coordinates": [[[91.73, 26.14], [91.74, 26.14], [91.74, 26.15], [91.73, 26.15], [91.73, 26.14]]]};
    const timestamp = 1736052071265;
    const band = "B2";
    
    const aoi = ee.Geometry(geometry);
    const dateEE = ee.Date(timestamp);
    const centroid = aoi.centroid(1);
    
    const collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(aoi)
      .filterDate(dateEE, dateEE.advance(1, 'day'));
      
    // Use the projection of the first image to ensure valid local UTM
    const nativeProj = collection.first().select(band).projection();
    
    const exportRegion = centroid.transform(nativeProj, 1).buffer(2560, 1).bounds(1);
    
    const image = collection.mosaic().toUint16();
    const singleBand = image.select([band]);
    
    singleBand.getDownloadURL({
        name: "test_download",
        region: exportRegion,
        dimensions: '512x512',
        crs: nativeProj,
        format: 'GEO_TIFF'
      }, async (url, err) => {
        if (err) console.error(err);
        else {
          const response = await fetch(url);
          const buffer = await response.arrayBuffer();
          fs.writeFileSync('test3.tif', Buffer.from(buffer));
          console.log('Saved test3.tif. Size: ' + buffer.byteLength);
        }
        process.exit();
      });
  }, (e) => console.error(e));
});
