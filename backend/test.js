const ee = require('@google/earthengine');
const privateKey = require('../server-credential/melodic-scarab-449316-q1-9b3b8126512a.json');

ee.data.authenticateViaPrivateKey(privateKey, () => {
  ee.initialize(null, null, () => {
    const geometry = {"type": "Polygon", "coordinates": [[[91.73, 26.14], [91.74, 26.14], [91.74, 26.15], [91.73, 26.15], [91.73, 26.14]]]};
    const timestamp = 1736052071265;
    const band = "B2";
    
    const aoi = ee.Geometry(geometry);
    const dateEE = ee.Date(timestamp);
    const centroid = aoi.centroid(1);
    const exportRegion = centroid.buffer(2560).bounds();
    
    const collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(exportRegion)
      .filterDate(dateEE, dateEE.advance(1, 'day'));
      
    const image = collection.mosaic().toUint16();
    const singleBand = image.select([band]);
    
    const stats = singleBand.reduceRegion({
      reducer: ee.Reducer.minMax(),
      geometry: exportRegion,
      scale: 10,
      maxPixels: 1e9
    });
    
    stats.evaluate((res, err) => {
      if(err) console.error(err);
      else console.log(JSON.stringify(res));
      process.exit();
    });
  }, (e) => console.error(e));
});
