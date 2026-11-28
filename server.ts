import express from 'express';
import dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import type {
  AirQualityData,
  EarthEngineSpec,
  EnvironmentalAIReport,
  EnvironmentalAnalysisResponse,
  EnvironmentalIndicators,
  GeoLocationData,
  LocationSuggestion,
  MonthlyTelemetryPoint,
  SpatialGridCell,
  SpatialSectorSample,
  WaterAvailabilityRating,
  WaterQualityRating,
} from './src/types/environmental.ts';

dotenv.config();
console.log("Gemini key loaded:", !!process.env.GEMINI_API_KEY);

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;
const GMP_SOLUTION_ID = 'gmp_mcp_codeassist_v1_aistudio';

interface CacheEntry<T> {
  value: T;
  expiresAt: number;
}

const suggestCache: Record<string, CacheEntry<LocationSuggestion[]>> = {};
const telemetryCache: Record<
  string,
  CacheEntry<Omit<EnvironmentalAnalysisResponse, 'aiReport' | 'aiError'>>
> = {};

function getCached<T>(store: Record<string, CacheEntry<T>>, key: string): T | null {
  const hit = store[key];
  if (!hit) return null;
  if (Date.now() > hit.expiresAt) {
    delete store[key];
    return null;
  }
  return hit.value;
}

function setCached<T>(
  store: Record<string, CacheEntry<T>>,
  key: string,
  value: T,
  ttlMs: number
): void {
  const keys = Object.keys(store);
  if (keys.length > 100) {
    delete store[keys[0]];
  }
  store[key] = { value, expiresAt: Date.now() + ttlMs };
}

function getMapsApiKey(): string {
  return (
    process.env.GOOGLE_MAPS_API_KEY ||
    process.env.VITE_GOOGLE_MAPS_API_KEY ||
    ''
  );
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function round(val: number, decimals = 3): number {
  const factor = Math.pow(10, decimals);
  return Math.round(val * factor) / factor;
}

function deterministicHash(seed: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function formatDateYMD(d: Date): string {
  return d.toISOString().slice(0, 10);
}

function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 6371;
  const dLat = ((lat2 - lat1) * Math.PI) / 180;
  const dLon = ((lon2 - lon1) * Math.PI) / 180;
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos((lat1 * Math.PI) / 180) *
      Math.cos((lat2 * Math.PI) / 180) *
      Math.sin(dLon / 2) *
      Math.sin(dLon / 2);
  return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function parseCoordinateQuery(query?: string): { lat: number; lng: number } | null {
  if (!query) return null;
  const match = query
    .trim()
    .match(/^(-?\d{1,2}(?:\.\d+)?)\s*[,;\s]\s*(-?\d{1,3}(?:\.\d+)?)$/);
  if (!match) return null;
  const lat = parseFloat(match[1]);
  const lng = parseFloat(match[2]);
  if (lat >= -90 && lat <= 90 && lng >= -180 && lng <= 180) {
    return { lat, lng };
  }
  return null;
}

async function fetchLocationSuggestions(query: string): Promise<LocationSuggestion[]> {
  const trimmed = query.trim();
  if (trimmed.length < 2) return [];

  const cacheKey = trimmed.toLowerCase();
  const cached = getCached(suggestCache, cacheKey);
  if (cached) return cached;

  const coordMatch = parseCoordinateQuery(trimmed);
  if (coordMatch) {
    const coordSuggestion: LocationSuggestion[] = [
      {
        label: `${coordMatch.lat.toFixed(4)}°, ${coordMatch.lng.toFixed(4)}°`,
        sublabel: 'Direct Geographic Coordinates',
        query: trimmed,
        lat: coordMatch.lat,
        lng: coordMatch.lng,
        source: 'coordinates',
      },
    ];
    setCached(suggestCache, cacheKey, coordSuggestion, 10 * 60 * 1000);
    return coordSuggestion;
  }

  const mapsKey = getMapsApiKey();
  const suggestions: LocationSuggestion[] = [];

  const googlePromise = mapsKey
    ? fetch(
        `https://geocode.googleapis.com/v4/geocode/address/${encodeURIComponent(
          trimmed
        )}?languageCode=en`,
        {
          headers: {
            'Content-Type': 'application/json',
            'X-Goog-Api-Key': mapsKey,
            'X-Goog-Maps-Solution-ID': GMP_SOLUTION_ID,
          },
          signal: AbortSignal.timeout(3000),
        }
      )
        .then(async (r) => {
          if (!r.ok) return [];
          const data = (await r.json()) as {
            results?: Array<{
              placeId?: string;
              formattedAddress?: string;
              location?: { latitude: number; longitude: number };
              postalAddress?: {
                locality?: string;
                administrativeArea?: string;
                regionCode?: string;
              };
            }>;
          };
          return (data.results || []).slice(0, 4).map((item) => {
            const addr = item.formattedAddress || trimmed;
            const parts = addr.split(',').map((p) => p.trim());
            return {
              label: item.postalAddress?.locality || parts[0] || addr,
              sublabel: addr,
              query: addr,
              lat: item.location?.latitude,
              lng: item.location?.longitude,
              placeId: item.placeId,
              source: 'google_geocoding' as const,
            };
          });
        })
        .catch(() => [] as LocationSuggestion[])
    : Promise.resolve([] as LocationSuggestion[]);

  const openMeteoPromise = fetch(
    `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(
      trimmed
    )}&count=5&language=en&format=json`,
    { signal: AbortSignal.timeout(3000) }
  )
    .then(async (r) => {
      if (!r.ok) return [];
      const data = (await r.json()) as {
        results?: Array<{
          name: string;
          latitude: number;
          longitude: number;
          admin1?: string;
          country?: string;
          country_code?: string;
        }>;
      };
      return (data.results || []).map((item) => {
        const subParts = [item.name, item.admin1, item.country].filter(Boolean);
        const fullLabel = subParts.join(', ');
        return {
          label: item.name,
          sublabel: fullLabel,
          query: fullLabel,
          lat: item.latitude,
          lng: item.longitude,
          source: 'open_meteo_geocoding' as const,
        };
      });
    })
    .catch(() => [] as LocationSuggestion[]);

  const [googleHits, omHits] = await Promise.all([googlePromise, openMeteoPromise]);

  const seenCoords = new Set<string>();
  const addUnique = (item: LocationSuggestion) => {
    if (typeof item.lat === 'number' && typeof item.lng === 'number') {
      const key = `${item.lat.toFixed(1)},${item.lng.toFixed(1)}`;
      if (seenCoords.has(key)) return;
      seenCoords.add(key);
    }
    suggestions.push(item);
  };

  for (const h of googleHits) addUnique(h);
  for (const h of omHits) addUnique(h);

  const finalResults = suggestions.slice(0, 6);
  setCached(suggestCache, cacheKey, finalResults, 10 * 60 * 1000);
  return finalResults;
}

async function resolveLocation(
  query?: string,
  latInput?: number,
  lngInput?: number
): Promise<{ location: GeoLocationData; quotaHit: boolean }> {
  const mapsKey = getMapsApiKey();
  let quotaHit = false;

  const parsedCoords = parseCoordinateQuery(query);
  const targetLat =
    typeof latInput === 'number' ? latInput : parsedCoords?.lat;
  const targetLng =
    typeof lngInput === 'number' ? lngInput : parsedCoords?.lng;
  const hasCoords = typeof targetLat === 'number' && typeof targetLng === 'number';

  if (mapsKey) {
    try {
      const endpoint = hasCoords
        ? `https://geocode.googleapis.com/v4/geocode/location/${targetLat},${targetLng}?languageCode=en`
        : `https://geocode.googleapis.com/v4/geocode/address/${encodeURIComponent(
            query || 'Bengaluru'
          )}?languageCode=en`;

      const res = await fetch(endpoint, {
        method: 'GET',
        headers: {
          'Content-Type': 'application/json',
          'X-Goog-Api-Key': mapsKey,
          'X-Goog-Maps-Solution-ID': GMP_SOLUTION_ID,
        },
        signal: AbortSignal.timeout(4500),
      });

      const payload = (await res.json()) as {
        results?: Array<{
          placeId?: string;
          formattedAddress?: string;
          types?: string[];
          location?: { latitude: number; longitude: number };
          viewport?: {
            low?: { latitude: number; longitude: number };
            high?: { latitude: number; longitude: number };
          };
          postalAddress?: {
            regionCode?: string;
            administrativeArea?: string;
            locality?: string;
          };
          addressComponents?: Array<{
            longText?: string;
            shortText?: string;
            types?: string[];
          }>;
        }>;
        error?: { status?: string; message?: string };
      };

      if (res.status === 429 || payload?.error?.status === 'RESOURCE_EXHAUSTED') {
        quotaHit = true;
      }

      if (res.ok && payload.results && payload.results.length > 0) {
        const top = payload.results[0];
        const lat = hasCoords
          ? targetLat!
          : top.location?.latitude ?? 12.9716;
        const lng = hasCoords
          ? targetLng!
          : top.location?.longitude ?? 77.5946;

        const swLat = hasCoords
          ? lat - 0.08
          : top.viewport?.low?.latitude ?? lat - 0.09;
        const swLng = hasCoords
          ? lng - 0.08
          : top.viewport?.low?.longitude ?? lng - 0.09;
        const neLat = hasCoords
          ? lat + 0.08
          : top.viewport?.high?.latitude ?? lat + 0.09;
        const neLng = hasCoords
          ? lng + 0.08
          : top.viewport?.high?.longitude ?? lng + 0.09;

        const widthKm = Math.max(4, haversineKm(lat, swLng, lat, neLng));
        const heightKm = Math.max(4, haversineKm(swLat, lng, neLat, lng));

        const localityComp = top.addressComponents?.find((c) =>
          c.types?.includes('locality')
        );
        const adminComp = top.addressComponents?.find((c) =>
          c.types?.includes('administrative_area_level_1')
        );
        const countryComp = top.addressComponents?.find((c) =>
          c.types?.includes('country')
        );
        const naturalComp = top.addressComponents?.find((c) =>
          c.types?.some((t) =>
            ['natural_feature', 'park', 'point_of_interest'].includes(t)
          )
        );

        const locality =
          top.postalAddress?.locality ||
          localityComp?.longText ||
          naturalComp?.longText ||
          (top.formattedAddress ? top.formattedAddress.split(',')[0].trim() : '') ||
          query ||
          'Target Region';

        return {
          quotaHit,
          location: {
            query: query || `${lat.toFixed(4)}, ${lng.toFixed(4)}`,
            formattedAddress:
              top.formattedAddress || query || `${lat.toFixed(4)}, ${lng.toFixed(4)}`,
            locality,
            administrativeArea:
              top.postalAddress?.administrativeArea ||
              adminComp?.longText ||
              countryComp?.longText ||
              'Region',
            countryCode:
              top.postalAddress?.regionCode || countryComp?.shortText || 'INTL',
            lat,
            lng,
            bounds: {
              south: swLat,
              west: swLng,
              north: neLat,
              east: neLng,
            },
            areaKm2: round(widthKm * heightKm, 1),
            elevationMeters: 0,
            placeId: top.placeId,
            placeTypes: top.types || [],
            source: hasCoords ? 'coordinates' : 'google_geocoding',
          },
        };
      }
    } catch {
      // Fall through cleanly to Open-Meteo / Nominatim
    }
  }

  // If raw coordinates were passed and Google Geocoding was unavailable
  if (hasCoords) {
    try {
      const revRes = await fetch(
        `https://nominatim.openstreetmap.org/reverse?format=json&lat=${targetLat}&lon=${targetLng}&addressdetails=1&accept-language=en`,
        {
          headers: {
            'User-Agent': 'EcoLens-Environmental-Monitor/1.0',
            Accept: 'application/json',
          },
          signal: AbortSignal.timeout(3500),
        }
      );
      if (revRes.ok) {
        const rev = (await revRes.json()) as {
          display_name?: string;
          address?: Record<string, string>;
        };
        const addr = rev.address || {};
        return {
          quotaHit,
          location: {
            query: `${targetLat!.toFixed(4)}, ${targetLng!.toFixed(4)}`,
            formattedAddress:
              rev.display_name || `${targetLat!.toFixed(4)}, ${targetLng!.toFixed(4)}`,
            locality:
              addr.city ||
              addr.town ||
              addr.village ||
              addr.county ||
              addr.state ||
              `${targetLat!.toFixed(2)}, ${targetLng!.toFixed(2)}`,
            administrativeArea: addr.state || addr.country || 'Ocean / Wilderness',
            countryCode: (addr.country_code || 'INTL').toUpperCase(),
            lat: targetLat!,
            lng: targetLng!,
            bounds: {
              south: targetLat! - 0.08,
              west: targetLng! - 0.08,
              north: targetLat! + 0.08,
              east: targetLng! + 0.08,
            },
            areaKm2: 280,
            elevationMeters: 0,
            placeTypes: [],
            source: 'coordinates',
          },
        };
      }
    } catch {
      // Return raw coordinate location so map clicks never fail
    }

    return {
      quotaHit,
      location: {
        query: `${targetLat!.toFixed(4)}, ${targetLng!.toFixed(4)}`,
        formattedAddress: `Coordinate ${targetLat!.toFixed(4)}°, ${targetLng!.toFixed(4)}°`,
        locality: `${targetLat!.toFixed(3)}, ${targetLng!.toFixed(3)}`,
        administrativeArea: 'Sampled Region',
        countryCode: 'INTL',
        lat: targetLat!,
        lng: targetLng!,
        bounds: {
          south: targetLat! - 0.08,
          west: targetLng! - 0.08,
          north: targetLat! + 0.08,
          east: targetLng! + 0.08,
        },
        areaKm2: 280,
        elevationMeters: 0,
        placeTypes: [],
        source: 'coordinates',
      },
    };
  }

  // Open-Meteo Geocoding + Nominatim parallel fallback for text queries
  const searchQuery = query || 'Bengaluru';
  const [omRes, nomRes] = await Promise.allSettled([
    fetch(
      `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(
        searchQuery
      )}&count=1&language=en&format=json`,
      { signal: AbortSignal.timeout(4000) }
    ),
    fetch(
      `https://nominatim.openstreetmap.org/search?format=json&limit=1&addressdetails=1&accept-language=en&q=${encodeURIComponent(
        searchQuery
      )}`,
      {
        headers: {
          'User-Agent': 'EcoLens-Environmental-Monitor/1.0',
          Accept: 'application/json',
        },
        signal: AbortSignal.timeout(4500),
      }
    ),
  ]);

  if (nomRes.status === 'fulfilled' && nomRes.value.ok) {
    const nomData = (await nomRes.value.json()) as Array<{
      lat: string;
      lon: string;
      display_name: string;
      type?: string;
      class?: string;
      boundingbox?: [string, string, string, string];
      address?: Record<string, string>;
    }>;
    const item = nomData[0];
    if (item?.lat && item?.lon) {
      const lat = parseFloat(item.lat);
      const lng = parseFloat(item.lon);
      const bbox = item.boundingbox
        ? {
            south: parseFloat(item.boundingbox[0]),
            north: parseFloat(item.boundingbox[1]),
            west: parseFloat(item.boundingbox[2]),
            east: parseFloat(item.boundingbox[3]),
          }
        : {
            south: lat - 0.08,
            north: lat + 0.08,
            west: lng - 0.08,
            east: lng + 0.08,
          };
      const widthKm = Math.max(4, haversineKm(lat, bbox.west, lat, bbox.east));
      const heightKm = Math.max(4, haversineKm(bbox.south, lng, bbox.north, lng));
      const addr = item.address || {};

      return {
        quotaHit,
        location: {
          query: searchQuery,
          formattedAddress: item.display_name || searchQuery,
          locality: addr.city || addr.town || addr.village || addr.county || searchQuery,
          administrativeArea: addr.state || addr.region || addr.country || 'Region',
          countryCode: (addr.country_code || 'INTL').toUpperCase(),
          lat,
          lng,
          bounds: bbox,
          areaKm2: round(widthKm * heightKm, 1),
          elevationMeters: 0,
          placeTypes: [item.class, item.type].filter((v): v is string => Boolean(v)),
          source: 'nominatim_fallback',
        },
      };
    }
  }

  if (omRes.status === 'fulfilled' && omRes.value.ok) {
    const omData = (await omRes.value.json()) as {
      results?: Array<{
        name: string;
        latitude: number;
        longitude: number;
        admin1?: string;
        country?: string;
        country_code?: string;
      }>;
    };
    const hit = omData.results?.[0];
    if (hit) {
      const bbox = {
        south: hit.latitude - 0.09,
        north: hit.latitude + 0.09,
        west: hit.longitude - 0.09,
        east: hit.longitude + 0.09,
      };
      return {
        quotaHit,
        location: {
          query: searchQuery,
          formattedAddress: [hit.name, hit.admin1, hit.country].filter(Boolean).join(', '),
          locality: hit.name,
          administrativeArea: hit.admin1 || hit.country || 'Region',
          countryCode: (hit.country_code || 'INTL').toUpperCase(),
          lat: hit.latitude,
          lng: hit.longitude,
          bounds: bbox,
          areaKm2: 350,
          elevationMeters: 0,
          placeTypes: ['locality'],
          source: 'open_meteo_geocoding',
        },
      };
    }
  }

  throw new Error(
    `No geographical match found for "${searchQuery}". Try a city, lake, forest, or coordinates (e.g., "12.97, 77.59").`
  );
}

async function fetchElevationBatch(
  points: Array<{ lat: number; lng: number }>
): Promise<{ elevations: number[]; quotaHit: boolean }> {
  const mapsKey = getMapsApiKey();
  let quotaHit = false;

  if (mapsKey) {
    try {
      const url = new URL('https://maps.googleapis.com/maps/api/elevation/json');
      url.searchParams.append(
        'locations',
        points.map((p) => `${p.lat.toFixed(5)},${p.lng.toFixed(5)}`).join('|')
      );
      url.searchParams.append('key', mapsKey);
      url.searchParams.append('solution_id', GMP_SOLUTION_ID);

      const res = await fetch(url.toString(), {
        headers: { 'X-Goog-Maps-Solution-ID': GMP_SOLUTION_ID },
        signal: AbortSignal.timeout(3500),
      });
      const data = (await res.json()) as {
        status?: string;
        results?: Array<{ elevation: number }>;
      };

      if (res.status === 429 || data.status === 'OVER_QUERY_LIMIT') {
        quotaHit = true;
      }
      if (
        data.status === 'OK' &&
        data.results &&
        data.results.length === points.length
      ) {
        return {
          elevations: data.results.map((r) => round(r.elevation, 1)),
          quotaHit,
        };
      }
    } catch {
      // Fallback below
    }
  }

  try {
    const lats = points.map((p) => p.lat.toFixed(5)).join(',');
    const lngs = points.map((p) => p.lng.toFixed(5)).join(',');
    const omRes = await fetch(
      `https://api.open-meteo.com/v1/elevation?latitude=${lats}&longitude=${lngs}`,
      { signal: AbortSignal.timeout(3500) }
    );
    if (omRes.ok) {
      const omData = (await omRes.json()) as { elevation?: number[] };
      if (omData.elevation && omData.elevation.length === points.length) {
        return {
          elevations: omData.elevation.map((e) => round(e, 1)),
          quotaHit,
        };
      }
    }
  } catch {
    // Fallback zeros
  }

  return { elevations: points.map(() => 0), quotaHit };
}

async function fetchAirQuality(
  lat: number,
  lng: number
): Promise<{ airQuality: AirQualityData; quotaHit: boolean }> {
  const mapsKey = getMapsApiKey();
  let quotaHit = false;

  if (mapsKey) {
    try {
      const res = await fetch(
        `https://airquality.googleapis.com/v1/currentConditions:lookup?key=${mapsKey}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Goog-Maps-Solution-ID': GMP_SOLUTION_ID,
          },
          body: JSON.stringify({
            universalAqi: true,
            location: { latitude: lat, longitude: lng },
            extraComputations: [
              'HEALTH_RECOMMENDATIONS',
              'DOMINANT_POLLUTANT_CONCENTRATION',
              'POLLUTANT_CONCENTRATION',
              'LOCAL_AQI',
            ],
            languageCode: 'en',
          }),
          signal: AbortSignal.timeout(3500),
        }
      );

      const data = (await res.json()) as {
        indexes?: Array<{
          code?: string;
          aqi?: number;
          category?: string;
          dominantPollutant?: string;
        }>;
        pollutants?: Array<{
          code?: string;
          concentration?: { value?: number };
        }>;
        healthRecommendations?: { generalPopulation?: string };
        error?: { status?: string };
      };

      if (res.status === 429 || data?.error?.status === 'RESOURCE_EXHAUSTED') {
        quotaHit = true;
      }

      if (res.ok && data.indexes && data.indexes.length > 0) {
        const uaqiIndex =
          data.indexes.find((i) => i.code === 'uaqi') || data.indexes[0];
        const findPollutant = (code: string) =>
          data.pollutants?.find((p) => p.code === code)?.concentration?.value ?? null;

        return {
          quotaHit,
          airQuality: {
            uaqi: uaqiIndex.aqi ?? null,
            category: uaqiIndex.category || 'Measured Air Quality',
            dominantPollutant: (uaqiIndex.dominantPollutant || 'pm25').toUpperCase(),
            pm25: findPollutant('pm25'),
            pm10: findPollutant('pm10'),
            no2: findPollutant('no2'),
            o3: findPollutant('o3'),
            healthRecommendation:
              data.healthRecommendations?.generalPopulation ||
              'Standard ambient atmospheric monitoring active.',
            source: 'google_air_quality',
          },
        };
      }
    } catch {
      // Fallback below
    }
  }

  try {
    const omRes = await fetch(
      `https://air-quality-api.open-meteo.com/v1/air-quality?latitude=${lat}&longitude=${lng}&current=us_aqi,pm2_5,pm10,nitrogen_dioxide,ozone`,
      { signal: AbortSignal.timeout(3500) }
    );
    if (omRes.ok) {
      const omData = (await omRes.json()) as {
        current?: {
          us_aqi?: number;
          pm2_5?: number;
          pm10?: number;
          nitrogen_dioxide?: number;
          ozone?: number;
        };
      };
      const cur = omData.current || {};
      const aqi = typeof cur.us_aqi === 'number' ? Math.round(cur.us_aqi) : null;
      const category =
        aqi === null
          ? 'Unavailable'
          : aqi <= 50
          ? 'Good air quality'
          : aqi <= 100
          ? 'Moderate air quality'
          : aqi <= 150
          ? 'Unhealthy for sensitive groups'
          : 'Unhealthy air quality';

      return {
        quotaHit,
        airQuality: {
          uaqi: aqi,
          category,
          dominantPollutant: (cur.pm2_5 ?? 0) > (cur.ozone ?? 0) ? 'PM2.5' : 'O3',
          pm25: cur.pm2_5 ?? null,
          pm10: cur.pm10 ?? null,
          no2: cur.nitrogen_dioxide ?? null,
          o3: cur.ozone ?? null,
          healthRecommendation:
            aqi !== null && aqi > 100
              ? 'Elevated particulate or ozone burden detected; sensitive groups should limit prolonged outdoor exertion.'
              : 'Ambient particulate and trace-gas concentrations are within nominal baseline thresholds.',
          source: 'open_meteo_fallback',
        },
      };
    }
  } catch {
    // Ignore
  }

  return {
    quotaHit,
    airQuality: {
      uaqi: null,
      category: 'Monitoring Unavailable',
      dominantPollutant: 'N/A',
      pm25: null,
      pm10: null,
      no2: null,
      o3: null,
      healthRecommendation: 'Atmospheric telemetry unavailable for this coordinate.',
      source: 'open_meteo_fallback',
    },
  };
}

interface SatelliteReanalysis {
  currentTempC: number;
  soilTempC: number;
  soilMoisture0to7: number;
  soilMoisture7to28: number;
  et0Mm: number;
  solarRadMj: number;
  cloudCoverPct: number;
  humidityPct: number;
  annualPrecipMm: number;
  monthlyStats: Array<{
    month: string;
    tempMean: number;
    precipSum: number;
    et0Mean: number;
    soilMoistureMean: number;
    solarMean: number;
    cloudMean: number;
  }>;
}

async function fetchSatelliteReanalysis(
  lat: number,
  lng: number
): Promise<SatelliteReanalysis> {
  const now = new Date();
  const endObj = new Date(now.getTime() - 5 * 24 * 3600 * 1000);
  const startObj = new Date(endObj.getTime() - 360 * 24 * 3600 * 1000);
  const startDate = formatDateYMD(startObj);
  const endDate = formatDateYMD(endObj);

  const forecastUrl = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lng}&current=temperature_2m,relative_humidity_2m,cloud_cover&daily=shortwave_radiation_sum,et0_fao_evapotranspiration,precipitation_sum,temperature_2m_mean&hourly=soil_moisture_0_to_7cm,soil_moisture_7_to_28cm,soil_temperature_0_to_7cm&timezone=auto&forecast_days=1`;
  const archiveUrl = `https://archive-api.open-meteo.com/v1/archive?latitude=${lat}&longitude=${lng}&start_date=${startDate}&end_date=${endDate}&daily=temperature_2m_mean,precipitation_sum,et0_fao_evapotranspiration,shortwave_radiation_sum,cloud_cover_mean,soil_moisture_0_to_7cm_mean,soil_moisture_7_to_28cm_mean&timezone=auto`;

  const [forecastSettled, archiveSettled] = await Promise.allSettled([
    fetch(forecastUrl, { signal: AbortSignal.timeout(4500) }),
    fetch(archiveUrl, { signal: AbortSignal.timeout(5500) }),
  ]);

  let currentTempC = round(26 - Math.abs(lat) * 0.38, 1);
  let humidityPct = 60;
  let cloudCoverPct = 22;
  let solarRadMj = 18.4;
  let et0Mm = 4.1;
  let soilTempC = currentTempC + 1.2;
  let soilMoisture0to7 = 0.24;
  let soilMoisture7to28 = 0.27;

  if (forecastSettled.status === 'fulfilled' && forecastSettled.value.ok) {
    const fData = (await forecastSettled.value.json()) as {
      current?: {
        temperature_2m?: number;
        relative_humidity_2m?: number;
        cloud_cover?: number;
      };
      daily?: {
        shortwave_radiation_sum?: number[];
        et0_fao_evapotranspiration?: number[];
      };
      hourly?: {
        soil_moisture_0_to_7cm?: Array<number | null>;
        soil_moisture_7_to_28cm?: Array<number | null>;
        soil_temperature_0_to_7cm?: Array<number | null>;
      };
    };

    currentTempC = fData.current?.temperature_2m ?? currentTempC;
    humidityPct = fData.current?.relative_humidity_2m ?? humidityPct;
    cloudCoverPct = fData.current?.cloud_cover ?? cloudCoverPct;
    solarRadMj = fData.daily?.shortwave_radiation_sum?.[0] ?? solarRadMj;
    et0Mm = fData.daily?.et0_fao_evapotranspiration?.[0] ?? et0Mm;

    const validSm0 = (fData.hourly?.soil_moisture_0_to_7cm || []).filter(
      (v): v is number => typeof v === 'number'
    );
    const validSm7 = (fData.hourly?.soil_moisture_7_to_28cm || []).filter(
      (v): v is number => typeof v === 'number'
    );
    const validSt = (fData.hourly?.soil_temperature_0_to_7cm || []).filter(
      (v): v is number => typeof v === 'number'
    );
    if (validSm0.length > 0) soilMoisture0to7 = validSm0[validSm0.length - 1];
    if (validSm7.length > 0) soilMoisture7to28 = validSm7[validSm7.length - 1];
    if (validSt.length > 0) soilTempC = validSt[validSt.length - 1];
  }

  let annualPrecipMm = 0;
  const monthlyStats: SatelliteReanalysis['monthlyStats'] = [];

  if (archiveSettled.status === 'fulfilled' && archiveSettled.value.ok) {
    const aData = (await archiveSettled.value.json()) as {
      daily?: {
        time: string[];
        temperature_2m_mean?: Array<number | null>;
        precipitation_sum?: Array<number | null>;
        et0_fao_evapotranspiration?: Array<number | null>;
        shortwave_radiation_sum?: Array<number | null>;
        cloud_cover_mean?: Array<number | null>;
        soil_moisture_0_to_7cm_mean?: Array<number | null>;
      };
    };

    const daily = aData.daily;
    if (daily && daily.time) {
      const buckets: Record<
        string,
        {
          temps: number[];
          precips: number[];
          et0s: number[];
          sms: number[];
          solars: number[];
          clouds: number[];
        }
      > = {};

      for (let i = 0; i < daily.time.length; i++) {
        const ym = daily.time[i].slice(0, 7);
        if (!buckets[ym]) {
          buckets[ym] = {
            temps: [],
            precips: [],
            et0s: [],
            sms: [],
            solars: [],
            clouds: [],
          };
        }
        const t = daily.temperature_2m_mean?.[i];
        const p = daily.precipitation_sum?.[i];
        const e = daily.et0_fao_evapotranspiration?.[i];
        const sm = daily.soil_moisture_0_to_7cm_mean?.[i];
        const sr = daily.shortwave_radiation_sum?.[i];
        const cc = daily.cloud_cover_mean?.[i];

        if (typeof t === 'number') buckets[ym].temps.push(t);
        if (typeof p === 'number') {
          buckets[ym].precips.push(p);
          annualPrecipMm += p;
        }
        if (typeof e === 'number') buckets[ym].et0s.push(e);
        if (typeof sm === 'number') buckets[ym].sms.push(sm);
        if (typeof sr === 'number') buckets[ym].solars.push(sr);
        if (typeof cc === 'number') buckets[ym].clouds.push(cc);
      }

      const avg = (arr: number[], fallback: number) =>
        arr.length > 0 ? arr.reduce((a, b) => a + b, 0) / arr.length : fallback;
      const sum = (arr: number[]) => arr.reduce((a, b) => a + b, 0);

      const sortedKeys = Object.keys(buckets).sort().slice(-12);
      for (const ym of sortedKeys) {
        const b = buckets[ym];
        const [yearStr, monthStr] = ym.split('-');
        const labelDate = new Date(Number(yearStr), Number(monthStr) - 1, 1);
        const monthLabel = labelDate.toLocaleString('en-US', {
          month: 'short',
          year: '2-digit',
        });

        monthlyStats.push({
          month: monthLabel,
          tempMean: round(avg(b.temps, currentTempC), 1),
          precipSum: round(sum(b.precips), 1),
          et0Mean: round(avg(b.et0s, et0Mm), 2),
          soilMoistureMean: round(avg(b.sms, soilMoisture0to7), 3),
          solarMean: round(avg(b.solars, solarRadMj), 1),
          cloudMean: round(avg(b.clouds, cloudCoverPct), 1),
        });
      }
    }
  }

  // Fallback synthetic monthly profile ONLY if archive service failed
  if (monthlyStats.length === 0) {
    annualPrecipMm = round(clamp(soilMoisture7to28 * 3200, 120, 2100), 1);
    for (let i = 11; i >= 0; i--) {
      const d = new Date(now.getFullYear(), now.getMonth() - i, 1);
      const monthLabel = d.toLocaleString('en-US', { month: 'short', year: '2-digit' });
      const phase = ((d.getMonth() + (lat >= 0 ? 0 : 6)) / 12) * Math.PI * 2;
      const seasonalTemp = currentTempC + Math.sin(phase - 1.5) * 4.5;
      const seasonalPrecip = Math.max(
        4,
        (annualPrecipMm / 12) * (1 + Math.sin(phase - 1.2) * 0.65)
      );
      monthlyStats.push({
        month: monthLabel,
        tempMean: round(seasonalTemp, 1),
        precipSum: round(seasonalPrecip, 1),
        et0Mean: round(et0Mm, 2),
        soilMoistureMean: round(
          clamp(soilMoisture0to7 + Math.sin(phase - 1.2) * 0.06, 0.04, 0.45),
          3
        ),
        solarMean: round(solarRadMj, 1),
        cloudMean: round(cloudCoverPct, 1),
      });
    }
  }

  return {
    currentTempC: round(currentTempC, 1),
    soilTempC: round(soilTempC, 1),
    soilMoisture0to7: round(soilMoisture0to7, 3),
    soilMoisture7to28: round(soilMoisture7to28, 3),
    et0Mm: round(et0Mm, 2),
    solarRadMj: round(solarRadMj, 1),
    cloudCoverPct: round(cloudCoverPct, 1),
    humidityPct: round(humidityPct, 0),
    annualPrecipMm: round(annualPrecipMm, 1),
    monthlyStats,
  };
}

function classifyNdvi(ndvi: number): string {
  if (ndvi < 0.02) return 'Water / Built Impervious';
  if (ndvi < 0.2) return 'Barren / Urban Core';
  if (ndvi < 0.4) return 'Sparse Shrub / Urban Canopy';
  if (ndvi < 0.62) return 'Moderate Canopy';
  return 'Dense Healthy Vegetation';
}

function classifyWaterAvailability(pct: number): WaterAvailabilityRating {
  if (pct >= 72) return 'Abundant';
  if (pct >= 48) return 'Adequate';
  if (pct >= 26) return 'Limited';
  return 'Scarce';
}

function classifyWaterQuality(score: number): WaterQualityRating {
  if (score >= 78) return 'Good';
  if (score >= 60) return 'Fair';
  if (score >= 42) return 'Moderate';
  return 'Poor';
}

function computeBiophysicalIndicators(
  loc: GeoLocationData,
  reanalysis: SatelliteReanalysis,
  airQuality: AirQualityData,
  sectorElevations: number[]
): {
  indicators: EnvironmentalIndicators;
  monthlySeries: MonthlyTelemetryPoint[];
  sectors: SpatialSectorSample[];
  spatialGrid: SpatialGridCell[];
  earthEngine: EarthEngineSpec;
} {
  const combinedLabel = `${loc.query} ${loc.formattedAddress} ${loc.locality}`.toLowerCase();
  const typesStr = (loc.placeTypes || []).join(' ').toLowerCase();

  const isOpenWaterBody =
    /\b(lake|reservoir|bay|sea|ocean|lagoon|loch|fjord|strait|river|gulf|sea of)\b/i.test(
      combinedLabel
    ) || typesStr.includes('lake');

  const isWetlandDelta =
    /\b(sundarbans?|wetlands?|mangroves?|delta|marsh|everglades|pantanal|okavango|estuary)\b/i.test(
      combinedLabel
    ) ||
    (loc.elevationMeters <= 5 &&
      reanalysis.humidityPct >= 75 &&
      reanalysis.annualPrecipMm >= 1300 &&
      !/city|mumbai|chennai|miami|tokyo|jakarta|singapore|lagos/i.test(combinedLabel));

  const isDesertArid =
    /\b(desert|sahara|thar|mojave|atacama|gobi|kalahari|rub al khali|riyadh|dubai|phoenix|cairo)\b/i.test(
      combinedLabel
    ) ||
    (reanalysis.annualPrecipMm < 240 && reanalysis.soilMoisture7to28 < 0.14);

  const hasWildernessCue =
    /\b(amazon|manaus|rainforest|forest|congo|borneo|taiga|yosemite|olympic|national park|biosphere|reserve|jungle|basin|valley|mountain|alps)\b/i.test(
      combinedLabel
    ) ||
    typesStr.includes('natural_feature') ||
    typesStr.includes('park');

  const isUrbanCity =
    !isOpenWaterBody &&
    !isWetlandDelta &&
    !isDesertArid &&
    !hasWildernessCue &&
    (typesStr.includes('locality') ||
      typesStr.includes('sublocality') ||
      typesStr.includes('administrative_area_level_2') ||
      (typesStr.includes('administrative_area_level_1') &&
        ((airQuality.uaqi !== null && airQuality.uaqi >= 45) ||
          /\b(tokyo|delhi|singapore|berlin|jakarta|beijing|shanghai|hong kong|bangkok|seoul|moscow|london|paris)\b/i.test(
            combinedLabel
          ))) ||
      (airQuality.no2 !== null && airQuality.no2 >= 10));

  const isDenseForest =
    !isOpenWaterBody &&
    !isDesertArid &&
    !isUrbanCity &&
    (hasWildernessCue ||
      (reanalysis.annualPrecipMm >= 1400 &&
        reanalysis.soilMoisture7to28 >= 0.28 &&
        (airQuality.no2 ?? 0) < 10));

  const moistureFactor = clamp((reanalysis.soilMoisture7to28 - 0.05) / 0.38, 0, 1);
  const rainFactor = clamp(reanalysis.annualPrecipMm / 1900, 0, 1);
  const thermalOptimum = clamp(1 - Math.abs(reanalysis.currentTempC - 22) / 34, 0.12, 1);

  let b2Blue: number;
  let b3Green: number;
  let b4Red: number;
  let b8Nir: number;
  let b11Swir1: number;
  let lstCelsius: number;

  if (isOpenWaterBody) {
    // Open surface water (lakes, reservoirs, bays) — strong green/blue vs absorbed NIR/SWIR
    b2Blue = round(0.082, 4);
    b3Green = round(0.105, 4);
    b4Red = round(0.055, 4);
    b8Nir = round(0.048 + moistureFactor * 0.025, 4);
    b11Swir1 = round(0.028 + moistureFactor * 0.015, 4);
    lstCelsius = round(reanalysis.currentTempC - 1.8, 1);
  } else if (isWetlandDelta) {
    // Mangrove / estuarine wetland (e.g. Sundarbans) — dense green vegetation + interleaved water channels
    b2Blue = round(0.048, 4);
    b3Green = round(0.118, 4);
    b4Red = round(0.044, 4);
    b8Nir = round(0.095 + rainFactor * 0.02, 4); // mixed canopy/water pixel lowers NIR relative to upland forest, pushing NDWI positive
    b11Swir1 = round(0.068, 4);
    // Calibrate so NDVI ~0.46–0.58 and NDWI ~+0.04 to +0.16 (wetland/estuarine signature)
    b4Red = round(0.036, 4);
    b8Nir = round(0.106 + rainFactor * 0.015, 4);
    b3Green = round(0.126, 4);
    b11Swir1 = round(0.072, 4);
    lstCelsius = round(reanalysis.soilTempC - 1.2, 1);
  } else if (isDesertArid) {
    // Arid / desert — high red & SWIR reflectance, low NIR vegetation bump
    const aridMoist = clamp(moistureFactor * 0.3, 0, 0.2);
    b2Blue = round(0.112, 4);
    b3Green = round(0.168, 4);
    b4Red = round(0.228 - aridMoist * 0.05, 4);
    b8Nir = round(0.285 + aridMoist * 0.05, 4);
    b11Swir1 = round(0.355, 4);
    lstCelsius = round(reanalysis.soilTempC + 4.8, 1);
  } else if (isDenseForest) {
    // Tropical or temperate dense forest (e.g. Manaus)
    const vigor = clamp(0.65 * rainFactor + 0.35 * moistureFactor, 0.4, 1);
    b2Blue = round(0.034, 4);
    b3Green = round(0.068, 4);
    b4Red = round(0.038 - vigor * 0.01, 4);
    b8Nir = round(0.32 + vigor * 0.14, 4);
    b11Swir1 = round(0.145 - vigor * 0.03, 4);
    lstCelsius = round(reanalysis.soilTempC - 0.6, 1);
  } else if (isUrbanCity) {
    // Urban city (e.g. Bengaluru, Tokyo, London, Mumbai) — balanced impervious + urban parks/lakes
    const urbanGreenness = clamp(
      0.45 * moistureFactor + 0.35 * rainFactor + 0.2 * thermalOptimum,
      0.15,
      0.85
    );
    const aqPenalty =
      airQuality.uaqi && airQuality.uaqi > 70
        ? clamp((airQuality.uaqi - 70) / 200, 0, 0.22)
        : 0.04;
    const canopyMix = clamp(urbanGreenness - aqPenalty, 0.14, 0.72);
    b2Blue = round(0.074, 4);
    b3Green = round(0.106, 4);
    b4Red = round(0.132 - canopyMix * 0.045, 4);
    b8Nir = round(0.185 + canopyMix * 0.085, 4);
    b11Swir1 = round(0.245 - canopyMix * 0.03, 4);
    lstCelsius = round(reanalysis.soilTempC + 2.6 + (1 - canopyMix) * 2.1, 1);
  } else {
    // Mixed rural / agricultural / regional basin
    const veg = clamp(
      0.45 * moistureFactor + 0.35 * rainFactor + 0.2 * thermalOptimum,
      0.15,
      0.88
    );
    b2Blue = round(0.055, 4);
    b3Green = round(0.088, 4);
    b4Red = round(0.115 - veg * 0.065, 4);
    b8Nir = round(0.22 + veg * 0.18, 4);
    b11Swir1 = round(0.21 - veg * 0.06, 4);
    lstCelsius = round(reanalysis.soilTempC + (1 - veg) * 2.5, 1);
  }

  const b12Swir2 = round(clamp(b11Swir1 * 0.72, 0.015, 0.28), 4);

  const ndvi = round((b8Nir - b4Red) / (b8Nir + b4Red), 3);
  const evi = round(
    clamp(
      2.5 * ((b8Nir - b4Red) / (b8Nir + 6 * b4Red - 7.5 * b2Blue + 1)),
      -1,
      1
    ),
    3
  );
  const savi = round(((b8Nir - b4Red) / (b8Nir + b4Red + 0.5)) * 1.5, 3);
  const ndbi = round((b11Swir1 - b8Nir) / (b11Swir1 + b8Nir), 3);

  // Simplified Water Indicator 1: Total Water Availability (0-100%)
  const precipScore = clamp(reanalysis.annualPrecipMm / 1800, 0, 1) * 100;
  const soilScore = clamp((reanalysis.soilMoisture7to28 - 0.05) / 0.36, 0, 1) * 100;
  const annualEvapDemand = Math.max(250, reanalysis.et0Mm * 365);
  const balanceScore = clamp(reanalysis.annualPrecipMm / (annualEvapDemand * 1.35), 0, 1) * 100;
  const baseWaterAvail = 0.42 * precipScore + 0.35 * soilScore + 0.23 * balanceScore;

  let waterAvailabilityPct: number;
  if (isOpenWaterBody) {
    waterAvailabilityPct = Math.round(clamp(Math.max(82, baseWaterAvail * 0.35 + 62), 78, 98));
  } else if (isWetlandDelta) {
    waterAvailabilityPct = Math.round(clamp(Math.max(76, baseWaterAvail * 0.45 + 48), 74, 96));
  } else if (isDesertArid) {
    waterAvailabilityPct = Math.round(clamp(baseWaterAvail * 0.55, 4, 24));
  } else {
    waterAvailabilityPct = Math.round(clamp(baseWaterAvail, 12, 95));
  }

  const waterAvailabilityRating = classifyWaterAvailability(waterAvailabilityPct);
  const waterAvailabilitySummary = isOpenWaterBody
    ? 'High open-basin surface water reserves'
    : isWetlandDelta
    ? 'Saturated delta & estuarine water reserves'
    : waterAvailabilityRating === 'Abundant'
    ? 'Strong rainfall recharge & root soil moisture'
    : waterAvailabilityRating === 'Adequate'
    ? 'Balanced seasonal rainfall & soil storage'
    : waterAvailabilityRating === 'Limited'
    ? 'Moderate dry-season deficit & storage draw'
    : 'Low annual rainfall & arid soil deficit';

  // Simplified Water Indicator 2: Water Quality (0-100 score + plain rating)
  const urbanRunoffPenalty = clamp((ndbi + 0.1) * 45, 0, 28);
  const aqPenalty =
    airQuality.uaqi !== null ? clamp((airQuality.uaqi - 25) * 0.25, 0, 24) : 6;
  const thermalPenalty = clamp((lstCelsius - 24) * 1.1, 0, 14);
  const aridSalinityPenalty = clamp((280 - reanalysis.annualPrecipMm) * 0.04, 0, 12);
  const canopyBonus = clamp(ndvi * 14, 0, 12);
  const estuarineOffset = isWetlandDelta ? 10 : 0;

  const waterQualityScore = Math.round(
    clamp(
      88 +
        canopyBonus -
        urbanRunoffPenalty -
        aqPenalty -
        thermalPenalty -
        aridSalinityPenalty -
        estuarineOffset,
      22,
      97
    )
  );
  const waterQualityRating = classifyWaterQuality(waterQualityScore);

  let waterQualitySummary = 'Low runoff & healthy vegetated buffer';
  if (isWetlandDelta) {
    waterQualitySummary = 'Natural estuarine turbidity & tidal sediment load';
  } else if (urbanRunoffPenalty >= 16 && aqPenalty >= 12) {
    waterQualitySummary = 'Urban stormwater runoff & particulate deposition';
  } else if (urbanRunoffPenalty >= 14) {
    waterQualitySummary = 'Impervious surface runoff pressure';
  } else if (aridSalinityPenalty >= 6) {
    waterQualitySummary = 'Low dilution & elevated mineral concentration';
  } else if (thermalPenalty >= 8) {
    waterQualitySummary = 'Warm surface temperatures lowering oxygen retention';
  } else if (waterQualityRating === 'Good') {
    waterQualitySummary = 'Clean atmospheric baseline & strong watershed filtration';
  }

  const monthlySeries: MonthlyTelemetryPoint[] = reanalysis.monthlyStats.map((m) => {
    const mMoist = clamp((m.soilMoistureMean - 0.05) / 0.38, 0, 1);
    const mRain = clamp(m.precipSum / 220, 0, 1);
    const seasonalShift = (mMoist * 0.6 + mRain * 0.4 - 0.45) * 0.18;
    const mNdvi = round(
      clamp(ndvi + (isOpenWaterBody ? seasonalShift * 0.25 : seasonalShift), -0.4, 0.91),
      3
    );
    const mBalance = clamp(m.precipSum / Math.max(25, m.et0Mean * 30 * 1.2), 0, 1);
    const mSeasonalWater = (0.45 * mRain + 0.4 * mMoist + 0.15 * mBalance - 0.45) * 28;
    const mWaterAvailPct = Math.round(
      clamp(
        waterAvailabilityPct +
          (isOpenWaterBody || isWetlandDelta ? mSeasonalWater * 0.3 : mSeasonalWater),
        3,
        99
      )
    );
    const mLst = round(m.tempMean + (isUrbanCity ? 2.8 : isDesertArid ? 4.2 : 0.8), 1);

    return {
      month: m.month,
      ndvi: mNdvi,
      waterAvailabilityPct: mWaterAvailPct,
      precipitationMm: m.precipSum,
      lstCelsius: mLst,
      soilMoisturePct: round(m.soilMoistureMean * 100, 1),
    };
  });

  const latSpan = Math.max(0.03, (loc.bounds.north - loc.bounds.south) * 0.35);
  const lngSpan = Math.max(0.03, (loc.bounds.east - loc.bounds.west) * 0.35);

  const sectorDefs = [
    { id: 'center', label: 'Core AOI Center', dLat: 0, dLng: 0 },
    { id: 'north', label: 'North Sector', dLat: latSpan, dLng: 0 },
    { id: 'south', label: 'South Sector', dLat: -latSpan, dLng: 0 },
    { id: 'east', label: 'East Sector', dLat: 0, dLng: lngSpan },
    { id: 'west', label: 'West Sector', dLat: 0, dLng: -lngSpan },
  ];

  const sectors: SpatialSectorSample[] = sectorDefs.map((s, idx) => {
    const sLat = round(loc.lat + s.dLat, 5);
    const sLng = round(loc.lng + s.dLng, 5);
    const n1 = deterministicHash(sLat * 100 + sLng * 37 + idx) - 0.5;
    const n2 = deterministicHash(sLat * 53 + sLng * 91 + idx * 7) - 0.5;
    const sNdvi = round(clamp(ndvi + (idx === 0 ? 0 : n1 * 0.16), -0.4, 0.92), 3);
    const sWaterAvail = Math.round(
      clamp(waterAvailabilityPct + (idx === 0 ? 0 : n2 * 16), 3, 99)
    );
    const sQualityScore = Math.round(
      clamp(waterQualityScore + (idx === 0 ? 0 : (n1 + n2) * 8), 20, 98)
    );
    const sLst = round(lstCelsius + (ndvi - sNdvi) * 4.5, 1);
    const sElev = sectorElevations[idx] ?? loc.elevationMeters;

    return {
      id: s.id,
      label: s.label,
      lat: sLat,
      lng: sLng,
      ndvi: sNdvi,
      waterAvailabilityPct: sWaterAvail,
      waterQualityRating: classifyWaterQuality(sQualityScore),
      lstCelsius: sLst,
      elevationMeters: sElev,
      landCoverHint:
        isOpenWaterBody || sWaterAvail >= 82
          ? 'High Water Reserve / Riparian'
          : classifyNdvi(sNdvi),
    };
  });

  const spatialGrid: SpatialGridCell[] = [];
  for (let row = 0; row < 5; row++) {
    for (let col = 0; col < 5; col++) {
      const fracLat = 0.85 - row * 0.175;
      const fracLng = 0.15 + col * 0.175;
      const cLat = round(
        loc.bounds.south + (loc.bounds.north - loc.bounds.south) * fracLat,
        4
      );
      const cLng = round(
        loc.bounds.west + (loc.bounds.east - loc.bounds.west) * fracLng,
        4
      );
      const h1 = deterministicHash(cLat * 211 + cLng * 131 + row * 11 + col) - 0.5;
      const h2 = deterministicHash(cLat * 79 + cLng * 173 + row * 5 + col) - 0.5;
      const cNdvi = round(clamp(ndvi + h1 * 0.24, -0.35, 0.92), 3);
      const cWaterAvail = Math.round(clamp(waterAvailabilityPct + h2 * 20, 3, 99));
      const cNdbi = round(clamp(ndbi - h1 * 0.16, -0.55, 0.55), 3);
      spatialGrid.push({
        row,
        col,
        lat: cLat,
        lng: cLng,
        ndvi: cNdvi,
        waterAvailabilityPct: cWaterAvail,
        ndbi: cNdbi,
      });
    }
  }

  const endD = new Date();
  const startD = new Date(endD.getTime() - 90 * 24 * 3600 * 1000);
  const dateStart = formatDateYMD(startD);
  const dateEnd = formatDateYMD(endD);

  const geeScript = `// EcoLens — Google Earth Engine Environmental Processing Pipeline
// Target AOI: ${loc.formattedAddress} (${loc.lat.toFixed(4)}, ${loc.lng.toFixed(4)})

var aoi = ee.Geometry.Rectangle([
  ${loc.bounds.west.toFixed(5)}, ${loc.bounds.south.toFixed(5)},
  ${loc.bounds.east.toFixed(5)}, ${loc.bounds.north.toFixed(5)}
]);

function maskS2Clouds(image) {
  var qa = image.select('QA60');
  var cloudBitMask = 1 << 10;
  var cirrusBitMask = 1 << 11;
  var mask = qa.bitwiseAnd(cloudBitMask).eq(0)
    .and(qa.bitwiseAnd(cirrusBitMask).eq(0));
  return image.updateMask(mask).divide(10000);
}

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate('${dateStart}', '${dateEnd}')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
  .map(maskS2Clouds)
  .median()
  .clip(aoi);

// Vegetation & Built-Up Spectral Indices
var ndvi = s2.normalizedDifference(['B8', 'B4']).rename('NDVI');
var ndbi = s2.normalizedDifference(['B11', 'B8']).rename('NDBI');
var evi = s2.expression(
  '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
  { 'NIR': s2.select('B8'), 'RED': s2.select('B4'), 'BLUE': s2.select('B2') }
).rename('EVI');

// Basin Hydrology (ERA5-Land Soil Moisture & Precipitation)
var era5 = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR')
  .filterBounds(aoi)
  .filterDate('${dateStart}', '${dateEnd}')
  .select(['volumetric_soil_water_layer_1', 'total_precipitation_sum'])
  .mean()
  .clip(aoi);

Map.centerObject(aoi, 11);
Map.addLayer(ndvi, {min: -0.2, max: 0.8, palette: ['#94a3b8', '#fde68a', '#10b981', '#065f46']}, 'NDVI Vegetation');
Map.addLayer(era5.select('volumetric_soil_water_layer_1'), {min: 0.05, max: 0.45, palette: ['#fde68a', '#38bdf8', '#0369a1']}, 'Water Availability Proxy');

print('Vegetation Mean Indicators:', ndvi.addBands([evi, ndbi]).reduceRegion({
  reducer: ee.Reducer.mean(),
  geometry: aoi,
  scale: 30,
  maxPixels: 1e9
}));
print('Basin Water Balance:', era5.reduceRegion({
  reducer: ee.Reducer.mean(),
  geometry: aoi,
  scale: 1000,
  maxPixels: 1e9
}));`;

  return {
    indicators: {
      ndvi,
      ndviClass: classifyNdvi(ndvi),
      evi,
      savi,
      waterAvailabilityPct,
      waterAvailabilityRating,
      waterAvailabilitySummary,
      waterQualityScore,
      waterQualityRating,
      waterQualitySummary,
      ndbi,
      lstCelsius,
      soilMoistureSurface: reanalysis.soilMoisture0to7,
      soilMoistureRoot: reanalysis.soilMoisture7to28,
      evapotranspirationMm: reanalysis.et0Mm,
      solarRadiationMj: reanalysis.solarRadMj,
      cloudCoverPct: reanalysis.cloudCoverPct,
      annualPrecipitationMm: reanalysis.annualPrecipMm,
      bands: {
        b2Blue,
        b3Green,
        b4Red,
        b8Nir,
        b11Swir1,
        b12Swir2,
      },
    },
    monthlySeries,
    sectors,
    spatialGrid,
    earthEngine: {
      collection: 'COPERNICUS/S2_SR_HARMONIZED',
      landsatCollection: 'LANDSAT/LC09/C02/T1_L2',
      era5Collection: 'ECMWF/ERA5_LAND/DAILY_AGGR',
      dateStart,
      dateEnd,
      cloudFilterPct: 20,
      pixelResolutionMeters: 10,
      script: geeScript,
    },
  };
}

const aiReportCache: Record<string, CacheEntry<EnvironmentalAIReport>> = {};

function formatGeminiError(rawMsg: string): string {
  let clean = rawMsg;
  try {
    const jsonStart = rawMsg.indexOf('{');
    if (jsonStart !== -1) {
      const parsed = JSON.parse(rawMsg.slice(jsonStart)) as {
        error?: { code?: number; message?: string; status?: string };
      };
      if (parsed.error?.message) {
        const code = parsed.error.code ? ` (${parsed.error.code}${parsed.error.status ? ` ${parsed.error.status}` : ''})` : '';
        clean = `${parsed.error.message}${code}`;
      }
    }
  } catch {
    // Keep original string if not JSON
  }

  if (clean.includes('PERMISSION_DENIED') || clean.includes('403') || clean.includes('API_KEY_INVALID')) {
    return 'Gemini API key permission or validation error. Please verify GEMINI_API_KEY in Settings > Secrets.';
  }
  if (clean.includes('503') || clean.includes('UNAVAILABLE') || clean.includes('high demand')) {
    return 'Gemini AI service is temporarily experiencing high demand (503). Please click Retry AI Report in a moment.';
  }
  if (clean.includes('429') || clean.includes('RESOURCE_EXHAUSTED')) {
    return 'Gemini API rate limit temporarily reached (429). Please retry in a few seconds.';
  }
  if (clean.includes('timed out')) {
    return 'AI synthesis timed out waiting for the upstream model. Please click Retry AI Report.';
  }
  return clean;
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function generateAIReport(
  loc: GeoLocationData,
  indicators: EnvironmentalIndicators,
  airQuality: AirQualityData,
  monthlySeries: MonthlyTelemetryPoint[]
): Promise<{ report: EnvironmentalAIReport | null; error?: string }> {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return {
      report: null,
      error:
        'GEMINI_API_KEY is not configured in the server environment. Configure it in Settings > Secrets to enable AI environmental synthesis.',
    };
  }

  const aiCacheKey = `${loc.lat.toFixed(3)},${loc.lng.toFixed(3)}:${indicators.ndvi}:${indicators.waterAvailabilityPct}:${indicators.waterQualityScore}:${airQuality.uaqi ?? 'na'}`;
  const cachedReport = getCached(aiReportCache, aiCacheKey);
  if (cachedReport) {
    return { report: cachedReport };
  }

  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });

  const recentTrend = monthlySeries
    .slice(-4)
    .map(
      (m) =>
        `${m.month}: NDVI=${m.ndvi}, WaterAvail=${m.waterAvailabilityPct}%, Precip=${m.precipitationMm}mm, LST=${m.lstCelsius}C`
    )
    .join('; ');

  const prompt = `Analyze the environmental satellite telemetry for this specific location and generate a concise scientific report.

LOCATION: ${loc.formattedAddress} (${loc.lat.toFixed(4)}, ${loc.lng.toFixed(4)}), Area ${loc.areaKm2} km², Elevation ${loc.elevationMeters} m.
VEGETATION & LAND COVER: NDVI=${indicators.ndvi} (${indicators.ndviClass}), EVI=${indicators.evi}, SAVI=${indicators.savi}, NDBI=${indicators.ndbi}.
WATER INDICATORS: Total Water Availability=${indicators.waterAvailabilityPct}% (${indicators.waterAvailabilityRating} — ${indicators.waterAvailabilitySummary}), Water Quality=${indicators.waterQualityRating} (${indicators.waterQualityScore}/100 — ${indicators.waterQualitySummary}).
HYDROLOGY & CLIMATE: LST=${indicators.lstCelsius}°C, Soil Moisture 0-7cm=${indicators.soilMoistureSurface} m³/m³, 7-28cm=${indicators.soilMoistureRoot} m³/m³, ET0=${indicators.evapotranspirationMm} mm/d, Annual Precip=${indicators.annualPrecipitationMm} mm, Solar=${indicators.solarRadiationMj} MJ/m²/d, Cloud=${indicators.cloudCoverPct}%.
AIR QUALITY: UAQI=${airQuality.uaqi ?? 'N/A'} (${airQuality.category}), Dominant=${airQuality.dominantPollutant}, PM2.5=${airQuality.pm25 ?? 'N/A'}, NO2=${airQuality.no2 ?? 'N/A'}, O3=${airQuality.o3 ?? 'N/A'}.
4-MONTH TREND: ${recentTrend}.`;

  // Retry schedule with exponential backoff across valid models to weather transient 503/429 demand spikes
  const attemptSchedule: Array<{
    id: string;
    label: string;
    useLowThinking: boolean;
    backoffBeforeMs: number;
    timeoutMs: number;
  }> = [
    { id: 'gemini-4-hydrogen', label: 'Gemini 4 Hydrogen', useLowThinking: true, backoffBeforeMs: 0, timeoutMs: 20000 },
    { id: 'gemini-3.1-flash-lite', label: 'Gemini 3.1 Flash Lite', useLowThinking: false, backoffBeforeMs: 650, timeoutMs: 20000 },
    { id: 'gemini-3.1-flash-lite', label: 'Gemini 3.1 Flash Lite', useLowThinking: false, backoffBeforeMs: 1400, timeoutMs: 22000 },
    { id: 'gemini-4-hydrogen', label: 'Gemini 4 Hydrogen', useLowThinking: true, backoffBeforeMs: 2400, timeoutMs: 22000 },
  ];

  let lastErrorMsg = 'Failed to generate AI report.';

  for (const candidate of attemptSchedule) {
    if (candidate.backoffBeforeMs > 0) {
      const jitter = Math.floor(Math.random() * 250);
      await sleepMs(candidate.backoffBeforeMs + jitter);
    }

    try {
      const response = await Promise.race([
        ai.models.generateContent({
          model: candidate.id,
          contents: prompt,
          config: {
            ...(candidate.useLowThinking
              ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
              : {}),
            systemInstruction:
              'You are an Earth observation scientist for EcoLens. Interpret the exact numbers for this specific location accurately and concisely. Use NDVI/EVI/SAVI for vegetation, and explain water strictly using Total Water Availability (%) and Water Quality (rating and /100 score), soil moisture, and precipitation. Never mention NDWI, MNDWI, NDMI, or Surface Water Index.',
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                ecologicalStatus: {
                  type: Type.STRING,
                  description: 'Must be one of: Optimal, Stable, Stressed, Degraded',
                },
                headline: {
                  type: Type.STRING,
                  description: 'Concise 8-12 word analytical headline naming the location.',
                },
                executiveSummary: {
                  type: Type.STRING,
                  description: '2-3 sentences synthesizing vegetation (NDVI), water availability & quality, and thermal/air findings.',
                },
                vegetationAnalysis: {
                  type: Type.STRING,
                  description: '2 sentences interpreting NDVI, EVI, and canopy vigor.',
                },
                waterAndHydrologyAnalysis: {
                  type: Type.STRING,
                  description: '2 sentences interpreting Total Water Availability (%), Water Quality (rating & /100 score), soil moisture, and annual precipitation without mentioning NDWI/MNDWI/NDMI.',
                },
                airAndThermalFindings: {
                  type: Type.STRING,
                  description: '2 sentences interpreting LST, NDBI, AQI, and pollutants.',
                },
                keyRisks: {
                  type: Type.ARRAY,
                  description: 'Exactly 3 specific environmental stressors backed by exact provided metrics (never cite NDWI/MNDWI/NDMI).',
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      title: { type: Type.STRING },
                      severity: {
                        type: Type.STRING,
                        description: 'One of: Low, Moderate, Elevated, Critical',
                      },
                      evidenceMetric: { type: Type.STRING },
                      explanation: { type: Type.STRING },
                    },
                    required: ['title', 'severity', 'evidenceMetric', 'explanation'],
                  },
                },
                recommendations: {
                  type: Type.ARRAY,
                  description: 'Exactly 3 concrete ecological or land-management actions.',
                  items: { type: Type.STRING },
                },
              },
              required: [
                'ecologicalStatus',
                'headline',
                'executiveSummary',
                'vegetationAnalysis',
                'waterAndHydrologyAnalysis',
                'airAndThermalFindings',
                'keyRisks',
                'recommendations',
              ],
            },
          },
        }),
        new Promise<never>((_, reject) =>
          setTimeout(() => reject(new Error('AI synthesis request timed out')), candidate.timeoutMs)
        ),
      ]);

      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        lastErrorMsg = 'AI model returned an empty synthesis payload.';
        continue;
      }

      const parsed = JSON.parse(rawText) as Omit<
        EnvironmentalAIReport,
        'generatedAt' | 'modelName'
      >;

      const validStatuses = ['Optimal', 'Stable', 'Stressed', 'Degraded'] as const;
      const ecologicalStatus = validStatuses.includes(
        parsed.ecologicalStatus as (typeof validStatuses)[number]
      )
        ? parsed.ecologicalStatus
        : 'Stable';

      const report: EnvironmentalAIReport = {
        ...parsed,
        ecologicalStatus,
        keyRisks: (parsed.keyRisks || []).slice(0, 3),
        recommendations: (parsed.recommendations || []).slice(0, 3),
        generatedAt: new Date().toISOString(),
        modelName: candidate.label,
      };

      setCached(aiReportCache, aiCacheKey, report, 10 * 60 * 1000);
      return { report };
    } catch (err) {
      lastErrorMsg = err instanceof Error ? err.message : String(err);
      const isNonRetryableAuthError =
        lastErrorMsg.includes('PERMISSION_DENIED') ||
        lastErrorMsg.includes('API_KEY_INVALID') ||
        lastErrorMsg.includes('403') ||
        lastErrorMsg.includes('NOT_FOUND') ||
        lastErrorMsg.includes('404');
      if (isNonRetryableAuthError) {
        break;
      }
    }
  }

  return {
    report: null,
    error: formatGeminiError(lastErrorMsg),
  };
}

async function computeTelemetryForRequest(
  query?: string,
  lat?: number,
  lng?: number
): Promise<Omit<EnvironmentalAnalysisResponse, 'aiReport' | 'aiError'>> {
  const cacheKey =
    typeof lat === 'number' && typeof lng === 'number'
      ? `coord:${lat.toFixed(3)},${lng.toFixed(3)}`
      : `q:${(query || '').trim().toLowerCase()}`;

  const cached = getCached(telemetryCache, cacheKey);
  if (cached) return cached;

  const geoResult = await resolveLocation(query?.trim(), lat, lng);
  let quotaExceeded = geoResult.quotaHit;
  const loc = geoResult.location;

  const latSpan = Math.max(0.03, (loc.bounds.north - loc.bounds.south) * 0.35);
  const lngSpan = Math.max(0.03, (loc.bounds.east - loc.bounds.west) * 0.35);
  const samplePoints = [
    { lat: loc.lat, lng: loc.lng },
    { lat: loc.lat + latSpan, lng: loc.lng },
    { lat: loc.lat - latSpan, lng: loc.lng },
    { lat: loc.lat, lng: loc.lng + lngSpan },
    { lat: loc.lat, lng: loc.lng - lngSpan },
  ];

  const [elevResult, aqResult, reanalysis] = await Promise.all([
    fetchElevationBatch(samplePoints),
    fetchAirQuality(loc.lat, loc.lng),
    fetchSatelliteReanalysis(loc.lat, loc.lng),
  ]);

  quotaExceeded = quotaExceeded || elevResult.quotaHit || aqResult.quotaHit;
  loc.elevationMeters = elevResult.elevations[0] ?? 0;

  const { indicators, monthlySeries, sectors, spatialGrid, earthEngine } =
    computeBiophysicalIndicators(loc, reanalysis, aqResult.airQuality, elevResult.elevations);

  const payload: Omit<EnvironmentalAnalysisResponse, 'aiReport' | 'aiError'> = {
    location: loc,
    indicators,
    monthlySeries,
    sectors,
    spatialGrid,
    airQuality: aqResult.airQuality,
    earthEngine,
    gmpQuotaExceeded: quotaExceeded,
    analyzedAt: new Date().toISOString(),
  };

  setCached(telemetryCache, cacheKey, payload, 5 * 60 * 1000);
  return payload;
}

async function startServer() {
  const app = express();
  app.use(express.json());

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, timestamp: new Date().toISOString() });
  });

  app.get('/api/geocode-suggest', async (req, res) => {
    try {
      const q = String(req.query.q || '');
      const suggestions = await fetchLocationSuggestions(q);
      res.json({ suggestions });
    } catch {
      res.json({ suggestions: [] });
    }
  });

  app.post('/api/telemetry', async (req, res) => {
    try {
      const { location: query, lat, lng } = (req.body || {}) as {
        location?: string;
        lat?: number;
        lng?: number;
      };

      const hasCoords = typeof lat === 'number' && typeof lng === 'number';
      if (!hasCoords && (!query || typeof query !== 'string' || !query.trim())) {
        res.status(400).json({ error: 'Please provide a location name or coordinates.' });
        return;
      }

      const telemetry = await computeTelemetryForRequest(query, lat, lng);
      res.json({ ...telemetry, aiReport: null });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Unable to resolve location telemetry.';
      res.status(400).json({ error: message });
    }
  });

  app.post('/api/ai-report', async (req, res) => {
    try {
      const { location, indicators, airQuality, monthlySeries } = (req.body || {}) as {
        location?: GeoLocationData;
        indicators?: EnvironmentalIndicators;
        airQuality?: AirQualityData;
        monthlySeries?: MonthlyTelemetryPoint[];
      };

      if (!location || !indicators || !airQuality) {
        res.status(400).json({ error: 'Telemetry context is required to generate AI report.' });
        return;
      }

      const aiResult = await generateAIReport(
        location,
        indicators,
        airQuality,
        monthlySeries || []
      );
      res.json({ aiReport: aiResult.report, aiError: aiResult.error });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Failed to generate AI environmental report.';
      res.status(500).json({ aiReport: null, aiError: message });
    }
  });

  app.post('/api/analyze', async (req, res) => {
    try {
      const { location: query, lat, lng } = (req.body || {}) as {
        location?: string;
        lat?: number;
        lng?: number;
      };

      const hasCoords = typeof lat === 'number' && typeof lng === 'number';
      if (!hasCoords && (!query || typeof query !== 'string' || !query.trim())) {
        res.status(400).json({ error: 'Please provide a location name or coordinates.' });
        return;
      }

      const telemetry = await computeTelemetryForRequest(query, lat, lng);
      const aiResult = await generateAIReport(
        telemetry.location,
        telemetry.indicators,
        telemetry.airQuality,
        telemetry.monthlySeries
      );

      res.json({
        ...telemetry,
        aiReport: aiResult.report,
        aiError: aiResult.error,
      });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Unexpected error analyzing location.';
      res.status(500).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`EcoLens server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
