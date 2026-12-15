// Mahonda: places that lost their vegetation and stayed bare (candidate sand pits), from Sentinel-2.
// Run in the Earth Engine Code Editor (https://code.earthengine.google.com), project sugar-517811:
// paste this whole file into a new script and press Run. Nothing to upload: the 79 field
// outlines are included below.
//
// Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
// Same method as scripts/sugarcane/bare_ground_patches.py (Python version of this script).
//
// Why this separates a sand pit from a harvest: cut cane (and ratoon regrowth) is green again
// within a few months, so a harvested field is bare in at most one or two quarterly composites. A sand
// pit, a new building or a cleared plot stays bare (or fills with water) quarter after quarter.
// The whole radar window is searched, not only the 79 fields, because pits are usually at the
// margins.
//
// Method
//  1. Sentinel-2 L2A, cloud/shadow/cirrus masked with SCL (3, 8, 9, 10).
//  2. One median NDVI per calendar quarter, 2019 to today. A cloudy quarter is skipped for that pixel.
//  3. Per pixel, walking back from the latest quarter: the run of bare quarters (NDVI < BARE)
//     that reaches the present. Any clear quarter that is not bare ends the run.
//  4. Flagged if the run covers at least MIN_QUARTERS clear quarters AND the pixel was vegetated
//     (NDVI >= VEG) in at least two clear quarters before the run, so roads, villages and rock
//     that were always bare are left out.
//  5. Flagged pixels grouped into patches of at least MIN_PIXELS connected 10 m pixels.
// A flag means "lost its vegetation and has not come back": a sand pit, a new building or yard,
// a field left fallow, or a pond. Check each one in high-resolution imagery or on the ground.
//
// Output: map layers (bare since which year, patches, fields), a table of patches in the
// Console, and two exports in the Tasks tab (CSV and GeoJSON to your Google Drive).

// ------------------------------------------------------------------ Settings
var START_YEAR = 2019;  // Sentinel-2 L2A (surface reflectance) over Zanzibar starts around December 2018
var BARE = 0.25;        // NDVI below this: bare soil, sand or water
var VEG = 0.45;         // NDVI at or above this: vegetated (cane, grass, bush)
var MIN_QUARTERS = 3;   // clear bare quarters in a row, up to now (a harvest can stay bare for two)
var MIN_PIXELS = 5;     // smallest patch: 5 connected 10 m pixels = 0.05 ha
var CRS = 'EPSG:32737'; // UTM 37S, as in the Python pipeline

// Whole radar window (MAHONDA_AOI_BOUNDS in config.py): west, south, east, north
var region = ee.Geometry.Rectangle([39.21161, -6.01652, 39.25678, -5.95774], 'EPSG:4326', false);

// 79 hand-drawn fields (data/aoi/mahonda_fields_manual.gpkg, simplified to 3 m): [field_id, type, coordinates]
var FIELDS_RAW = [[1,"Polygon",[[[39.237729,-5.961528],[39.242549,-5.961853],[39.242633,-5.965005],[39.237503,-5.964482],[39.237729,-5.961528]]]],[2,"Polygon",[[[39.232457,-5.963945],[39.232514,-5.96263],[39.233432,-5.961457],[39.233743,-5.961259],[39.237687,-5.961542],[39.237418,-5.964454],[39.232457,-5.963945]]]],[3,"Polygon",[[[39.229955,-5.9655],[39.230549,-5.963902],[39.232273,-5.964072],[39.232203,-5.965867],[39.229955,-5.9655]]]],[4,"Polygon",[[[39.232273,-5.965938],[39.232344,-5.9641],[39.235496,-5.964312],[39.235439,-5.966418],[39.232273,-5.965938]]]],[5,"Polygon",[[[39.23568,-5.964369],[39.23739,-5.964567],[39.23722,-5.966687],[39.235609,-5.966432],[39.23568,-5.964369]]]],[6,"Polygon",[[[39.237475,-5.964595],[39.238945,-5.964722],[39.238831,-5.966998],[39.237319,-5.966729],[39.237475,-5.964595]]]],[7,"Polygon",[[[39.239029,-5.96475],[39.24074,-5.964906],[39.2404,-5.967238],[39.23893,-5.96704],[39.239029,-5.96475]]]],[8,"Polygon",[[[39.240824,-5.964934],[39.242577,-5.96509],[39.242633,-5.967577],[39.240499,-5.967238],[39.240824,-5.964934]]]],[9,"Polygon",[[[39.229913,-5.965598],[39.229319,-5.967068],[39.23209,-5.967747],[39.232203,-5.965994],[39.229913,-5.965598]]]],[10,"Polygon",[[[39.232259,-5.966037],[39.235482,-5.966503],[39.235439,-5.968609],[39.23216,-5.967817],[39.232259,-5.966037]]]],[11,"Polygon",[[[39.235595,-5.966574],[39.237206,-5.966814],[39.237022,-5.968991],[39.23551,-5.968609],[39.235595,-5.966574]]]],[12,"Polygon",[[[39.237291,-5.966856],[39.238803,-5.967097],[39.238521,-5.96933],[39.237107,-5.969047],[39.237291,-5.966856]]]],[13,"Polygon",[[[39.238902,-5.967167],[39.240372,-5.967337],[39.240217,-5.96974],[39.238605,-5.96933],[39.238902,-5.967167]]]],[14,"Polygon",[[[39.240471,-5.967351],[39.242605,-5.96769],[39.242633,-5.970347],[39.240301,-5.96981],[39.240471,-5.967351]]]],[15,"Polygon",[[[39.229297,-5.967137],[39.229022,-5.967764],[39.232001,-5.969097],[39.23206,-5.967862],[39.229297,-5.967137]]]],[16,"Polygon",[[[39.232119,-5.969116],[39.232158,-5.96794],[39.237078,-5.969097],[39.236862,-5.971292],[39.232119,-5.969116]]]],[17,"Polygon",[[[39.237156,-5.969136],[39.238509,-5.969391],[39.238273,-5.971978],[39.23696,-5.971312],[39.237156,-5.969136]]]],[18,"Polygon",[[[39.238623,-5.969476],[39.240176,-5.969817],[39.239836,-5.972711],[39.238367,-5.972051],[39.238623,-5.969476]]]],[19,"Polygon",[[[39.240261,-5.969923],[39.242645,-5.970434],[39.242709,-5.973967],[39.239921,-5.972732],[39.240261,-5.969923]]]],[20,"Polygon",[[[39.228949,-5.967924],[39.230637,-5.968602],[39.229801,-5.970543],[39.228223,-5.969833],[39.228949,-5.967924]]]],[21,"Polygon",[[[39.2307,-5.968666],[39.231994,-5.969249],[39.231221,-5.97119],[39.22988,-5.970606],[39.2307,-5.968666]]]],[22,"Polygon",[[[39.23212,-5.969297],[39.233698,-5.969944],[39.232846,-5.971884],[39.231332,-5.971237],[39.23212,-5.969297]]]],[23,"Polygon",[[[39.233761,-5.970007],[39.235371,-5.970733],[39.234503,-5.972642],[39.232957,-5.971932],[39.233761,-5.970007]]]],[24,"Polygon",[[[39.23545,-5.970796],[39.236838,-5.971395],[39.236033,-5.97332],[39.234598,-5.972689],[39.23545,-5.970796]]]],[25,"Polygon",[[[39.228176,-5.969881],[39.229754,-5.970575],[39.229091,-5.9722],[39.227513,-5.971443],[39.228176,-5.969881]]]],[26,"Polygon",[[[39.229833,-5.970638],[39.231111,-5.971222],[39.230369,-5.972831],[39.229154,-5.972231],[39.229833,-5.970638]]]],[27,"Polygon",[[[39.231347,-5.971301],[39.232846,-5.971963],[39.23212,-5.97373],[39.23059,-5.972926],[39.231347,-5.971301]]]],[28,"Polygon",[[[39.232925,-5.972011],[39.234487,-5.972705],[39.233746,-5.97444],[39.232152,-5.973746],[39.232925,-5.972011]]]],[29,"Polygon",[[[39.234535,-5.972721],[39.236002,-5.973383],[39.235276,-5.975198],[39.233793,-5.974519],[39.234535,-5.972721]]]],[30,"Polygon",[[[39.236885,-5.971364],[39.238227,-5.971979],[39.236775,-5.975892],[39.235276,-5.975292],[39.236885,-5.971364]]]],[31,"Polygon",[[[39.238274,-5.972058],[39.23982,-5.972752],[39.238369,-5.97676],[39.236822,-5.975987],[39.238274,-5.972058]]]],[32,"Polygon",[[[39.239883,-5.972831],[39.241556,-5.973509],[39.240041,-5.977612],[39.238416,-5.976823],[39.239883,-5.972831]]]],[33,"Polygon",[[[39.241619,-5.973573],[39.242692,-5.97403],[39.242739,-5.977501],[39.24255,-5.978764],[39.240136,-5.977628],[39.241619,-5.973573]]]],[34,"Polygon",[[[39.227466,-5.971585],[39.229138,-5.972295],[39.227466,-5.976286],[39.225872,-5.975561],[39.227466,-5.971585]]]],[35,"Polygon",[[[39.22917,-5.972358],[39.230306,-5.97291],[39.228665,-5.976839],[39.227529,-5.976334],[39.22917,-5.972358]]]],[36,"Polygon",[[[39.230558,-5.973036],[39.232105,-5.973794],[39.230416,-5.977864],[39.22887,-5.97706],[39.230558,-5.973036]]]],[37,"Polygon",[[[39.232152,-5.973857],[39.233698,-5.974519],[39.232073,-5.978669],[39.23048,-5.977896],[39.232152,-5.973857]]]],[38,"Polygon",[[[39.233746,-5.974567],[39.235245,-5.975308],[39.233619,-5.979442],[39.232089,-5.978701],[39.233746,-5.974567]]]],[39,"Polygon",[[[39.235276,-5.975403],[39.236696,-5.976018],[39.235181,-5.980263],[39.233746,-5.979489],[39.235276,-5.975403]]]],[40,"Polygon",[[[39.236759,-5.976081],[39.238274,-5.976791],[39.236712,-5.981036],[39.23526,-5.980263],[39.236759,-5.976081]]]],[41,"Polygon",[[[39.238353,-5.97687],[39.240025,-5.977675],[39.238384,-5.981951],[39.236791,-5.981083],[39.238353,-5.97687]]]],[42,"Polygon",[[[39.240136,-5.977722],[39.242471,-5.978827],[39.241161,-5.983324],[39.238448,-5.982014],[39.240136,-5.977722]]]],[43,"Polygon",[[[39.225779,-5.97567],[39.227448,-5.976414],[39.22594,-5.980135],[39.224311,-5.97927],[39.225779,-5.97567]]]],[44,"Polygon",[[[39.227529,-5.976495],[39.228574,-5.976977],[39.226986,-5.980818],[39.226,-5.980215],[39.227529,-5.976495]]]],[45,"Polygon",[[[39.228795,-5.977158],[39.230364,-5.977943],[39.228795,-5.981804],[39.227187,-5.980838],[39.228795,-5.977158]]]],[46,"Polygon",[[[39.230445,-5.978023],[39.232033,-5.978787],[39.230465,-5.982709],[39.228876,-5.981864],[39.230445,-5.978023]]]],[47,"Polygon",[[[39.232114,-5.978827],[39.233582,-5.979551],[39.231993,-5.983634],[39.230545,-5.982769],[39.232114,-5.978827]]]],[48,"Polygon",[[[39.233682,-5.979632],[39.23505,-5.980356],[39.233622,-5.984458],[39.232114,-5.983694],[39.233682,-5.979632]]]],[49,"Polygon",[[[39.235191,-5.980436],[39.236679,-5.98114],[39.23505,-5.985323],[39.233682,-5.984519],[39.235191,-5.980436]]]],[50,"Polygon",[[[39.236739,-5.98118],[39.238388,-5.982025],[39.23682,-5.986288],[39.23513,-5.985383],[39.236739,-5.98118]]]],[51,"Polygon",[[[39.238428,-5.982085],[39.241103,-5.983453],[39.239876,-5.987958],[39.23688,-5.986329],[39.238428,-5.982085]]]],[52,"Polygon",[[[39.22775,-5.981462],[39.227126,-5.981321],[39.226583,-5.981583],[39.225316,-5.98299],[39.226543,-5.983594],[39.22775,-5.981462]]]],[53,"Polygon",[[[39.22785,-5.981562],[39.228715,-5.982045],[39.22773,-5.984378],[39.226603,-5.983654],[39.22785,-5.981562]]]],[54,"Polygon",[[[39.228775,-5.982105],[39.230424,-5.98297],[39.229459,-5.985323],[39.22781,-5.984418],[39.228775,-5.982105]]]],[55,"Polygon",[[[39.230485,-5.983051],[39.231893,-5.983855],[39.230947,-5.986208],[39.22958,-5.985404],[39.230485,-5.983051]]]],[56,"Polygon",[[[39.232154,-5.983956],[39.233461,-5.98472],[39.232596,-5.987012],[39.231169,-5.986329],[39.232154,-5.983956]]]],[57,"Polygon",[[[39.233582,-5.9848],[39.234849,-5.985544],[39.234145,-5.987897],[39.232737,-5.987113],[39.233582,-5.9848]]]],[58,"Polygon",[[[39.234929,-5.985625],[39.236659,-5.98653],[39.235794,-5.988903],[39.234225,-5.987937],[39.234929,-5.985625]]]],[59,"Polygon",[[[39.236759,-5.98665],[39.238006,-5.987294],[39.237061,-5.989586],[39.235854,-5.988923],[39.236759,-5.98665]]]],[60,"Polygon",[[[39.238127,-5.987354],[39.239796,-5.988219],[39.239072,-5.990733],[39.237182,-5.989687],[39.238127,-5.987354]]]],[61,"Polygon",[[[39.225276,-5.983071],[39.226422,-5.983674],[39.225477,-5.985464],[39.223949,-5.984599],[39.225276,-5.983071]]]],[62,"Polygon",[[[39.226523,-5.983734],[39.227649,-5.984438],[39.226965,-5.986268],[39.225538,-5.985564],[39.226523,-5.983734]]]],[63,"Polygon",[[[39.22775,-5.984539],[39.229379,-5.985383],[39.228735,-5.987254],[39.226986,-5.986389],[39.22775,-5.984539]]]],[64,"Polygon",[[[39.229459,-5.985484],[39.230927,-5.986308],[39.230123,-5.988159],[39.228795,-5.987314],[39.229459,-5.985484]]]],[65,"Polygon",[[[39.231088,-5.986409],[39.232596,-5.987153],[39.231852,-5.989104],[39.230344,-5.988179],[39.231088,-5.986409]]]],[66,"Polygon",[[[39.232697,-5.987213],[39.234125,-5.987998],[39.233481,-5.990089],[39.231893,-5.989124],[39.232697,-5.987213]]]],[67,"Polygon",[[[39.234205,-5.988078],[39.235714,-5.988983],[39.23505,-5.990914],[39.233521,-5.990109],[39.234205,-5.988078]]]],[68,"Polygon",[[[39.235774,-5.989023],[39.237041,-5.989707],[39.236256,-5.991638],[39.23509,-5.990954],[39.235774,-5.989023]]]],[69,"Polygon",[[[39.237101,-5.989747],[39.239012,-5.990753],[39.238408,-5.992985],[39.236357,-5.991638],[39.237101,-5.989747]]]],[70,"Polygon",[[[39.223868,-5.9847],[39.225437,-5.985585],[39.22413,-5.988018],[39.221757,-5.98667],[39.222642,-5.986208],[39.223868,-5.9847]]]],[71,"Polygon",[[[39.225457,-5.985685],[39.226925,-5.986409],[39.2259,-5.989003],[39.22421,-5.988038],[39.225457,-5.985685]]]],[72,"Polygon",[[[39.226986,-5.98651],[39.228675,-5.987394],[39.227629,-5.990029],[39.22598,-5.989064],[39.226986,-5.98651]]]],[73,"Polygon",[[[39.228755,-5.987435],[39.230083,-5.988219],[39.229037,-5.990813],[39.227689,-5.990089],[39.228755,-5.987435]]]],[74,"Polygon",[[[39.230344,-5.98834],[39.231852,-5.989204],[39.230927,-5.991899],[39.229238,-5.990994],[39.230344,-5.98834]]]],[75,"Polygon",[[[39.231913,-5.989245],[39.233461,-5.99017],[39.232677,-5.992945],[39.230947,-5.991919],[39.231913,-5.989245]]]],[76,"Polygon",[[[39.233521,-5.99023],[39.23501,-5.990994],[39.234024,-5.993649],[39.232737,-5.992965],[39.233521,-5.99023]]]],[77,"Polygon",[[[39.23505,-5.991055],[39.236156,-5.991678],[39.235191,-5.994292],[39.234085,-5.993709],[39.23505,-5.991055]]]],[78,"Polygon",[[[39.236196,-5.991799],[39.237242,-5.992422],[39.236317,-5.994936],[39.235271,-5.994312],[39.236196,-5.991799]]]],[79,"Polygon",[[[39.237322,-5.992543],[39.238348,-5.993046],[39.237624,-5.99572],[39.236458,-5.995057],[39.237322,-5.992543]]]]];
var fields = ee.FeatureCollection(FIELDS_RAW.map(function (f) {
  return ee.Feature(ee.Geometry({type: f[1], coordinates: f[2]}, 'EPSG:4326', false), {field_id: f[0]});
}));

// ------------------------------------------------------------------ Quarterly composites
var today = new Date();
var quarters = [];   // [{label, start, end}]
for (var y = START_YEAR; y <= today.getFullYear(); y++) {
  for (var q = 0; q < 4; q++) {
    var start = new Date(Date.UTC(y, q * 3, 1));
    if (start > today) break;
    var end = new Date(Date.UTC(y, q * 3 + 3, 1));
    quarters.push({label: y + 'Q' + (q + 1), start: start, end: end});
  }
}
var labels = quarters.map(function (x) { return x.label; });

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).map(function (img) {
  var scl = img.select('SCL');
  var clear = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
  var ndvi = img.normalizedDifference(['B8', 'B4']).rename('ndvi');
  var mndwi = img.normalizedDifference(['B3', 'B11']).rename('mndwi');   // > 0: open water
  return ndvi.addBands(mndwi).updateMask(clear).copyProperties(img, ['system:time_start']);
});
var EMPTY = ee.Image.constant([0, 0]).rename(['ndvi', 'mndwi']).updateMask(0);  // a quarter with no photo
var comps = quarters.map(function (x) {
  var col = s2.filterDate(ee.Date(x.start.getTime()), ee.Date(x.end.getTime()));
  return ee.Image(ee.Algorithms.If(col.size().gt(0), col.median(), EMPTY));
});

// ------------------------------------------------------------------ Bare run up to the present
var alive = ee.Image(1), onset = ee.Image(-1), nBare = ee.Image(0);
for (var i = comps.length - 1; i >= 0; i--) {
  var nd = comps[i].select('ndvi');
  var valid = nd.mask().unmask(0);
  var v = nd.unmask(1);
  var step = alive.and(valid.and(v.lt(BARE)));
  onset = onset.where(step, i);
  nBare = nBare.add(step);
  alive = alive.and(valid.and(v.gte(BARE)).not());
}
var vegBefore = ee.Image(0), ndviSum = ee.Image(0);
for (var j = 0; j < comps.length; j++) {
  var n2 = comps[j].select('ndvi');
  var isVeg = n2.mask().unmask(0).and(onset.gt(j)).and(n2.unmask(0).gte(VEG));
  vegBefore = vegBefore.add(isVeg);
  ndviSum = ndviSum.add(n2.unmask(0).multiply(isVeg));
}
var ndviBefore = ndviSum.divide(vegBefore.max(1));
var latest = ee.ImageCollection(comps.slice().reverse()).reduce(ee.Reducer.firstNonNull());

var flag = onset.gte(0).and(nBare.gte(MIN_QUARTERS)).and(vegBefore.gte(2));
flag = flag.and(flag.selfMask().connectedPixelCount(100, true).gte(MIN_PIXELS).unmask(0)).clip(region);

// Year the bare run began, for the map
var onsetYear = ee.Image.constant(0);
for (var k = 0; k < quarters.length; k++) onsetYear = onsetYear.where(onset.eq(k), quarters[k].start.getUTCFullYear());

// ------------------------------------------------------------------ Patches
var stats = flag.selfMask().rename('flag').addBands([
  onset.rename('onset'), nBare.rename('n_bare'), ndviBefore.rename('ndvi_before'),
  latest.select(0).rename('ndvi_now'), latest.select(1).gt(0).rename('water_now')]);
var reducer = ee.Reducer.mode().forEach(['onset'])
  .combine(ee.Reducer.median().forEach(['n_bare', 'ndvi_before', 'ndvi_now']), null, false)
  .combine(ee.Reducer.mean().forEach(['water_now']), null, false);
var vec = stats.reduceToVectors({geometry: region, scale: 10, crs: CRS, geometryType: 'polygon',
  eightConnected: true, labelProperty: 'flag', reducer: reducer, maxPixels: 1e9});

var labelList = ee.List(labels);
var patches = vec.map(function (p) {
  var g = p.geometry(1);
  var near = fields.filterBounds(g).map(function (f) {
    return f.set('overlap', f.geometry(1).intersection(g, 1).area(1));
  }).sort('overlap', false);
  var inField = ee.Algorithms.If(near.size().gt(0), ee.Feature(near.first()).get('field_id'), 0);
  var c = g.centroid(1).coordinates();
  return ee.Feature(g, {
    area_ha: ee.Number(g.area(1)).divide(1e4),
    bare_since: labelList.get(ee.Number(p.get('onset')).int()),
    quarters_bare: p.get('n_bare'),
    ndvi_before: p.get('ndvi_before'),
    ndvi_now: p.get('ndvi_now'),
    water_now: p.get('water_now'),
    in_field: inField,
    dist_to_field_m: fields.geometry(1).distance(g, 1),
    lon: c.get(0), lat: c.get(1)
  });
}).sort('area_ha', false);

// ------------------------------------------------------------------ Map
Map.centerObject(region, 14);
Map.setOptions('SATELLITE');
var recent = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
  .filterDate(ee.Date(Date.now()).advance(-1, 'year'), ee.Date(Date.now()))
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20)).median();
Map.addLayer(recent.clip(region), {bands: ['B4', 'B3', 'B2'], min: 0, max: 2500}, 'Sentinel-2, last 12 months', false);
var PALETTE = ['#3b0f70', '#5b2a86', '#8c2981', '#b73779', '#de4968', '#f7705c', '#fe9f6d', '#fecf92', '#fcfdbf', '#ffffff'];
Map.addLayer(onsetYear.updateMask(flag), {min: START_YEAR, max: today.getFullYear(), palette: PALETTE}, 'Bare since (year)');
Map.addLayer(ee.Image().paint(fields, 0, 1), {palette: ['#4ade80']}, 'Fields (79)');
Map.addLayer(ee.Image().paint(patches, 0, 2), {palette: ['#ff2d2d']}, 'Patches');
Map.addLayer(ee.Image().paint(ee.FeatureCollection([ee.Feature(region)]), 0, 1), {palette: ['#ffffff']}, 'Radar window');

var legend = ui.Panel({style: {position: 'bottom-left', padding: '6px 8px'}});
legend.add(ui.Label('Bare since', {fontWeight: 'bold', margin: '0 0 4px 0'}));
var years = today.getFullYear() - START_YEAR + 1;
for (var yy = 0; yy < years; yy++) {
  var col = PALETTE[Math.round(yy * (PALETTE.length - 1) / Math.max(years - 1, 1))];
  legend.add(ui.Panel([ui.Label('', {backgroundColor: col, padding: '6px', margin: '0 6px 2px 0'}),
                       ui.Label(String(START_YEAR + yy), {margin: '0 0 2px 0'})], ui.Panel.Layout.Flow('horizontal')));
}
legend.add(ui.Label('Red outline: patch  ·  Green: field', {fontSize: '11px', margin: '4px 0 0 0'}));
Map.add(legend);

// ------------------------------------------------------------------ Console and exports
print('Quarters used:', labels[0] + ' to ' + labels[labels.length - 1], '(' + labels.length + ')');
print('Patches found:', patches.size());
print('Total area (ha):', patches.aggregate_sum('area_ha'));
print('Biggest 25 (click a row to see it; the Inspector tab shows values at any point):', patches.limit(25));

var COLS = ['area_ha', 'bare_since', 'quarters_bare', 'ndvi_before', 'ndvi_now', 'water_now',
            'in_field', 'dist_to_field_m', 'lon', 'lat'];
Export.table.toDrive({collection: patches, description: 'mahonda_bare_patches_csv',
  fileNamePrefix: 'mahonda_bare_patches', fileFormat: 'CSV', selectors: COLS});
Export.table.toDrive({collection: patches, description: 'mahonda_bare_patches_geojson',
  fileNamePrefix: 'mahonda_bare_patches', fileFormat: 'GeoJSON'});
