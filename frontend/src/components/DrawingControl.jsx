import { useEffect, useRef } from 'react';
import { useMap } from 'react-leaflet';
import L from 'leaflet';

import 'leaflet/dist/leaflet.css';
import 'leaflet-draw/dist/leaflet.draw.css';
import 'leaflet-draw';

const DrawingControl = ({ onAOISelected }) => {
  const map = useMap();

  const drawControlRef = useRef(null);
  const drawnItemsRef = useRef(null);

  useEffect(() => {
    // Prevent duplicate initialization in React StrictMode
    if (drawControlRef.current) return;

    // Create feature group
    const drawnItems = new L.FeatureGroup();
    drawnItemsRef.current = drawnItems;

    map.addLayer(drawnItems);

    // Draw control
    const drawControl = new L.Control.Draw({
      position: 'topright',

      edit: {
        featureGroup: drawnItems,
        remove: true,
      },

      draw: {
        polygon: false,
        polyline: false,
        circle: false,
        marker: false,
        circlemarker: false,

        rectangle: {
          shapeOptions: {
            color: '#f43f5e',
            weight: 3,
            fill: true,
            fillColor: '#f43f5e',
            fillOpacity: 0.2,
          },
        },
      },
    });

    drawControlRef.current = drawControl;

    map.addControl(drawControl);

    // Disable map drag while drawing
    map.on('draw:drawstart', () => {
      map.dragging.disable();
    });

    map.on('draw:drawstop', () => {
      map.dragging.enable();
    });

    // On create AOI
    const onCreate = (e) => {
      const layer = e.layer;

      // Remove previous AOI
      drawnItems.clearLayers();

      // Add new AOI
      drawnItems.addLayer(layer);

      // Convert to GeoJSON
      const geojson = layer.toGeoJSON();

      console.log('AOI Selected:', geojson);

      // Send geometry to parent
      onAOISelected(geojson.geometry);
    };

    // On delete AOI
    const onDelete = () => {
      onAOISelected(null);
    };

    map.on(L.Draw.Event.CREATED, onCreate);
    map.on(L.Draw.Event.DELETED, onDelete);

    // Cleanup
    return () => {
      map.off(L.Draw.Event.CREATED, onCreate);
      map.off(L.Draw.Event.DELETED, onDelete);

      map.off('draw:drawstart');
      map.off('draw:drawstop');

      if (drawControlRef.current) {
        map.removeControl(drawControlRef.current);
      }

      if (drawnItemsRef.current) {
        map.removeLayer(drawnItemsRef.current);
      }

      drawControlRef.current = null;
      drawnItemsRef.current = null;
    };
  }, [map, onAOISelected]);

  return null;
};

export default DrawingControl;