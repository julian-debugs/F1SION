/**
 * F1SION driver utility helpers.
 */

/**
 * Format seconds into MM:SS.sss format (F1 style)
 * e.g., 64.314 -> "1:04.314"
 */
export function formatTimeMMSS(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00.000';
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}:${secs.toFixed(3).padStart(6, '0')}`;
}

/**
 * Gap to a reference lap in F1 timing-tower style, e.g. 0.304 -> "+0.304"
 */
export function formatGap(seconds: number): string {
  if (!Number.isFinite(seconds)) return '';
  return `+${Math.max(0, seconds).toFixed(3)}`;
}

/**
 * Timing-screen colour for a sector split against the pole lap's split:
 * purple when it matches or beats it, yellow when slower.
 */
export type SectorTiming = 'purple' | 'yellow' | null;

export function sectorTiming(split?: number, benchmark?: number): SectorTiming {
  if (!split || !benchmark) return null;
  return split <= benchmark + 0.0005 ? 'purple' : 'yellow';
}

/**
 * Known driver numbers to F1 CDN headshot URLs mapping.
 * These are the official Formula 1 driver headshots from the F1 media CDN.
 * Format: driver_number -> URL path (will be prefixed with https://media.formula1.com/content/dam/fom-website/drivers/)
 */
const DRIVER_HEADSHOTS: Record<number, string> = {
  // 2026 F1 Driver Lineup
  1: '2026/MaxVerstappen.jpg',
  11: '2026/SergioPerez.jpg',
  4: '2026/LandoNorris.jpg',
  44: '2026/LewisHamilton.jpg',
  63: '2026/GeorgeRussell.jpg',
  55: '2026/CarlosSainz.jpg',
  16: '2026/CharlesLeclerc.jpg',
  77: '2026/ValtteriBottas.jpg',
  24: '2026/GuanyuZhou.jpg',
  10: '2026/PierreGasly.jpg',
  31: '2026/EstebanOcon.jpg',
  14: '2026/FernandoAlonso.jpg',
  18: '2026/LanceStroll.jpg',
  22: '2026/YukiTsunoda.jpg',
  23: '2026/AlexanderAlbon.jpg',
  2: '2026/LoganSargeant.jpg',
  20: '2026/KevinMagnussen.jpg',
  27: '2026/NicoHulkenberg.jpg',
  3: '2026/DanielRicciardo.jpg',
  81: '2026/OscarPiastri.jpg',
  // F2/Reserve drivers (for testing sessions)
  30: '2025/IsackHadjar.jpg',  // Hadjar - using 2025 as fallback
  38: '2025/OllieBearman.jpg', // Bearman - using 2025 as fallback
  40: '2025/AyumuIwasa.jpg',   // Iwasa
  35: '2025/FrancoColapinto.jpg', // Colapinto (placeholder for Lindblad)
  36: '2025/FrancoColapinto.jpg', // Colapinto
  // Historical drivers
  5: '2024/SebastianVettel.jpg',
  7: '2023/LiamLawson.jpg',
  9: '2023/MickSchumacher.jpg',
  47: '2023/MickSchumacher.jpg',
  60: '2023/FelipeDrugovich.jpg',
};

const F1_CDN_BASE = 'https://media.formula1.com/content/dam/fom-website/drivers';
const FALLBACK_IMAGE = 'https://media.formula1.com/content/dam/fom-website/drivers/2025/f1-generic-driver.jpg';

/**
 * Locally bundled driver headshots (frontend/public/drivers/*.png).
 * Keyed by lowercase last name (plus common spelling variants); these take
 * priority over the remote F1 CDN images.
 */
const LOCAL_DRIVER_IMAGES: Record<string, string> = {
  albon: 'albon',
  alonso: 'alonso',
  antonelli: 'antonelli',
  bearman: 'bearman',
  bortoleto: 'bortoleto',
  bottas: 'bottas',
  camara: 'camara',
  colapinto: 'colapinto',
  hadjar: 'hadjar',
  hamilton: 'hamilton',
  hirakawa: 'hirakawa',
  huelkenberg: 'huelkenberg',
  hulkenberg: 'huelkenberg', // URL spelling variant
  lawson: 'lawson',
  leclerc: 'leclerc',
  lindblad: 'lindblad',
  norris: 'norris',
  ocon: 'ocon',
  perez: 'perez',
  piastri: 'piastri',
  russel: 'russel',
  russell: 'russel', // URL spelling variant
  sainz: 'sainz',
  stroll: 'stroll',
  tsunoda: 'tsunoda',
  verstappen: 'verstappen',
};

const LOCAL_IMAGE_BASE = '/drivers/';

/**
 * Fallback for drivers OpenF1 has no headshot_url for at all (e.g. rookies —
 * Rafael Camara's driver record carries `headshot_url: null`). Keyed by the
 * permanent racing number so the locally bundled image is still found.
 */
const LOCAL_DRIVER_IMAGES_BY_NUMBER: Record<number, string> = {
  51: 'camara',
};

/**
 * Tries to resolve a locally bundled headshot from an F1 CDN URL.
 * OpenF1 URLs embed the full name, e.g.:
 *   .../drivers/2025/MAXVER01_Max_Verstappen/maxver01.png.transform/1col/image.png
 */
function resolveLocalDriverImage(url: string): string | undefined {
  const match = url.match(/([A-Za-z]+(?:_[A-Za-z]+)+)\/[a-z]+0\d\.(?:png|jpg)/);
  if (!match) return undefined;
  const tokens = match[1].toLowerCase().split('_');
  for (const token of tokens) {
    const file = LOCAL_DRIVER_IMAGES[token];
    if (file) return `${LOCAL_IMAGE_BASE}${file}.png`;
  }
  return undefined;
}

/**
 * Strips the OpenF1 Cloudinary fallback prefix from headshot URLs so the
 * actual F1 media CDN image is loaded directly.
 *
 * OpenF1 returns URLs like:
 *   https://media.formula1.com/d_driver_fallback_image.png/content/dam/fom-website/drivers/2025/MAXVER01.../maxver01.png
 *
 * The real image lives at:
 *   https://media.formula1.com/content/dam/fom-website/drivers/2025/MAXVER01.../maxver01.png
 *
 * Also provides fallback headshots for known drivers and a generic image.
 */
export function cleanHeadshotUrl(
  url?: string | null,
  driverNumber?: number,
): string | undefined {
  // No URL at all? Try the locally bundled image via the racing number
  // before giving up (rookies like Camara ship with headshot_url: null).
  if (!url) {
    const byNumber = driverNumber !== undefined
      ? LOCAL_DRIVER_IMAGES_BY_NUMBER[driverNumber]
      : undefined;
    return byNumber ? `${LOCAL_IMAGE_BASE}${byNumber}.png` : undefined;
  }

  // Locally bundled headshots first — they cover the full current lineup
  // and override stale/missing CDN images.
  const local = url.includes('/')
    ? resolveLocalDriverImage(url)
    : undefined;
  if (local) return local;

  const FALLBACK_PREFIX = 'd_driver_fallback_image.png/';
  const idx = url.indexOf(FALLBACK_PREFIX);
  
  if (idx !== -1) {
    const cleaned = url.slice(idx + FALLBACK_PREFIX.length);
    // Try to extract driver number from URL path (e.g., drivers/2025/MAXVER01...)
    const driverMatch = cleaned.match(/drivers[\/]\d{4}[\/]([A-Z0-9]+)_/);
    if (driverMatch) {
      // Extract driver code (e.g., MAXVER01)
      const driverCode = driverMatch[1];
      // Map driver code to known drivers
      const driverMap: Record<string, number> = {
        MAXVER01: 1,   // Max Verstappen
        SERPER01: 11,  // Sergio Perez
        LANNOR01: 4,   // Lando Norris
        LEWHAM01: 44,  // Lewis Hamilton
        GEORUS01: 63,  // George Russell
        CARSAI01: 55,  // Carlos Sainz
        CHARLE01: 16,  // Charles Leclerc
        VALBOT01: 77,  // Valtteri Bottas
        GUANYU01: 24,  // Guanyu Zhou
        PIEGAS01: 10,  // Pierre Gasly
        ESTOCO01: 31,  // Esteban Ocon
        FERALO01: 14,  // Fernando Alonso
        LANSTR01: 18, // Lance Stroll
        YUKTSU01: 22,  // Yuki Tsunoda
        ALEXALB01: 23, // Alexander Albon
        LOGSAR01: 2,   // Logan Sargeant
        KEVMAG01: 20,  // Kevin Magnussen
        NICHUL01: 27,  // Nico Hulkenberg
        DANRIC01: 3,   // Daniel Ricciardo
        OSCPIA01: 81,  // Oscar Piastri
      };
      if (driverMap[driverCode]) {
        const driverNum = driverMap[driverCode];
        if (DRIVER_HEADSHOTS[driverNum]) {
          return `${F1_CDN_BASE}/${DRIVER_HEADSHOTS[driverNum]}?imw=370`;
        }
      }
      // Fallback: use cleaned path directly
      return `https://media.formula1.com/${cleaned}`;
    }
    return `https://media.formula1.com/${cleaned}`;
  }

  // Check if it's already a valid F1 CDN URL
  if (url.includes('media.formula1.com')) {
    return url;
  }

  // Try to extract driver number from URL and use our mapping
  const numMatch = url.match(/(\d+)/);
  if (numMatch) {
    const driverNum = parseInt(numMatch[1], 10);
    if (DRIVER_HEADSHOTS[driverNum]) {
      return `${F1_CDN_BASE}/${DRIVER_HEADSHOTS[driverNum]}?imw=370`;
    }
  }

  // Return generic fallback
  return FALLBACK_IMAGE;
}

/**
 * Returns a formatted full name: "Max VERSTAPPEN" → "Max Verstappen"
 * Falls back to broadcast_name if full_name is unavailable.
 */
export function formatDriverName(fullName?: string, broadcastName?: string): string {
  if (fullName) {
    // OpenF1 returns "Max VERSTAPPEN" – title-case the last name part
    const parts = fullName.trim().split(' ');
    return parts.map((p) => p.charAt(0).toUpperCase() + p.slice(1).toLowerCase()).join(' ');
  }
  return broadcastName ?? '';
}


/**
 * Driver as returned by the drivers endpoint. `no_classification` is an
 * optional flag from the backend (no classified result/time); declared
 * structurally here so this works before/after the shared type gains it.
 */
type ClassifiableDriver = {
  driver_number: number;
  position?: number | null;
  no_classification?: boolean | null;
};

export interface StandingRow<T extends ClassifiableDriver> {
  driver: T;
  /** Fastest lap in seconds; undefined when the driver set no time */
  lapTime?: number;
  /** False when the driver has no classification/time ("No time") */
  classified: boolean;
  /** Real position from the API; null when none exists (never invented) */
  position: number | null;
}

/**
 * Orders drivers for the qualifying tower. The backend `no_classification`
 * flag is authoritative when present; otherwise a driver is classified when
 * they have a lap time (or, with no lap data at all, an API position).
 * Classified drivers come first by API position (missing last), then lap
 * time; unclassified drivers follow. Positions are only ever the API value.
 */
export function buildStandings<T extends ClassifiableDriver>(
  drivers: T[],
  lapTimes: Map<number, number>,
): StandingRow<T>[] {
  const anyTimes = lapTimes.size > 0;
  const rows = drivers.map((driver): StandingRow<T> => {
    const lapTime = lapTimes.get(driver.driver_number);
    const position = driver.position ?? null;
    const classified =
      typeof driver.no_classification === 'boolean'
        ? !driver.no_classification
        : lapTime !== undefined || (!anyTimes && position !== null);
    return { driver, lapTime, classified, position: classified ? position : null };
  });
  return rows.sort((a, b) => {
    if (a.classified !== b.classified) return a.classified ? -1 : 1;
    if (a.classified) {
      if (a.position !== b.position) {
        if (a.position === null) return 1;
        if (b.position === null) return -1;
        return a.position - b.position;
      }
      if (a.lapTime !== undefined && b.lapTime !== undefined && a.lapTime !== b.lapTime) {
        return a.lapTime - b.lapTime;
      }
    }
    return a.driver.driver_number - b.driver.driver_number;
  });
}

/** "P3" for a classified driver, "—" for none (never a fake number). */
export function formatPosition(position: number | null): string {
  return position === null ? '—' : `P${position}`;
}
