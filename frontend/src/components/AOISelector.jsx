import { useEffect, useRef, useCallback } from 'react';
import { useMap } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet-draw';
import 'leaflet-draw/dist/leaflet.draw.css';

/**
 * Renders a draggable + resizable rectangle on the map.
 * The rectangle represents the AOI (Area of Interest).
 * - Drag the rectangle body to move it
 * - Drag the corner/edge handles to resize it
 * - onAOIChange(geometry) is called whenever the AOI changes
 */
const AOISelector = ({ onAOIChange }) => {
  const map = useMap();
  const rectRef = useRef(null);
  const isDraggingRef = useRef(false);
  const dragStartRef = useRef(null);
  const dragBoundsRef = useRef(null);

  const reportBounds = useCallback((rect) => {
    const b = rect.getBounds();
    const geometry = {
      type: 'Polygon',
      coordinates: [[
        [b.getWest(), b.getSouth()],
        [b.getEast(), b.getSouth()],
        [b.getEast(), b.getNorth()],
        [b.getWest(), b.getNorth()],
        [b.getWest(), b.getSouth()],
      ]],
    };
    onAOIChange(geometry);
  }, [onAOIChange]);

  useEffect(() => {
    // Prevent duplicate init in StrictMode
    if (rectRef.current) return;

    // Create initial AOI rectangle — exactly 5.12km x 5.12km
    const center = map.getCenter();
    // 5.12 km x 5.12 km => offset from center is 2.56 km
    const latOffset = 2.56 / 111.32; // approx degrees latitude
    const lngOffset = 2.56 / (111.32 * Math.cos(center.lat * Math.PI / 180));
    
    const initialBounds = L.latLngBounds(
      [center.lat - latOffset, center.lng - lngOffset],
      [center.lat + latOffset, center.lng + lngOffset]
    );

    const rect = L.rectangle(initialBounds, {
      color: '#38bdf8',
      weight: 2,
      fillColor: '#38bdf8',
      fillOpacity: 0.12,
      dashArray: '10, 6',
      interactive: true,
      className: 'aoi-rectangle',
    });

    rect.addTo(map);
    rectRef.current = rect;

    // Report initial bounds
    reportBounds(rect);

    // ── Drag behaviour ──
    // mousedown on the rectangle body starts dragging
    const onMouseDown = (e) => {
      // Don't start drag if they clicked an edit handle
      if (e.originalEvent && e.originalEvent.target &&
          e.originalEvent.target.closest('.leaflet-editing-icon')) {
        return;
      }
      isDraggingRef.current = true;
      dragStartRef.current = e.latlng;
      dragBoundsRef.current = rect.getBounds();
      map.dragging.disable();
      L.DomEvent.stop(e);
    };

    const onMouseMove = (e) => {
      if (!isDraggingRef.current || !dragStartRef.current) return;

      const dLat = e.latlng.lat - dragStartRef.current.lat;
      const dLng = e.latlng.lng - dragStartRef.current.lng;
      const sb = dragBoundsRef.current;

      const newBounds = L.latLngBounds(
        [sb.getSouthWest().lat + dLat, sb.getSouthWest().lng + dLng],
        [sb.getNorthEast().lat + dLat, sb.getNorthEast().lng + dLng]
      );

      rect.setBounds(newBounds);

      // Re-enable editing so handles follow
      if (rect.editing) {
        rect.editing.disable();
        rect.editing.enable();
      }
    };

    const onMouseUp = () => {
      if (isDraggingRef.current) {
        isDraggingRef.current = false;
        dragStartRef.current = null;
        dragBoundsRef.current = null;
        map.dragging.enable();
        reportBounds(rect);
      }
    };

    rect.on('mousedown', onMouseDown);
    map.on('mousemove', onMouseMove);
    map.on('mouseup', onMouseUp);

    // Cleanup
    return () => {
      rect.off('mousedown', onMouseDown);
      map.off('mousemove', onMouseMove);
      map.off('mouseup', onMouseUp);

      map.removeLayer(rect);
      rectRef.current = null;
    };
  }, [map, reportBounds]);

  return null;
};

export default AOISelector;