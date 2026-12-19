/** SVG coordinate transformation shared by the circuit maps. */
export const SVG_WIDTH = 1000;
export const SVG_HEIGHT = 650;
// Generous padding: the sector pills float LABEL_OFFSET (44 units) beyond the
// track outline, so the track must be drawn small enough that those pills
// never leave the viewBox at the top/bottom edge.
const PADDING = 84;

// Computes the shared viewport transform so raw telemetry coordinates map
// identically for the track polyline and the trajectory playback
export const computeViewport = (bounds: { min_x: number; max_y: number; width: number; height: number }) => {
  const safeWidth = bounds.width > 0 ? bounds.width : 1000;
  const safeHeight = bounds.height > 0 ? bounds.height : 1000;
  const aspect = safeWidth / safeHeight;

  const availableWidth = SVG_WIDTH - PADDING * 2;
  const availableHeight = SVG_HEIGHT - PADDING * 2;

  let drawWidth = availableWidth;
  let drawHeight = availableWidth / aspect;

  if (drawHeight > availableHeight) {
    drawHeight = availableHeight;
    drawWidth = availableHeight * aspect;
  }

  return {
    offsetX: PADDING + (availableWidth - drawWidth) / 2,
    offsetY: PADDING + (availableHeight - drawHeight) / 2,
    drawWidth,
    drawHeight,
    safeWidth,
    safeHeight,
  };
};
