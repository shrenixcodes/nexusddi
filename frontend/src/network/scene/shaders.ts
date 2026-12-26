/**
 * The soft clay material shared by everything in the network, plus the vertex
 * programs that place drugs, bonds, strands and rings.
 *
 * Positions live in a texture instead of per-object matrices. Bonds and strands
 * look up both of their ends there, so they follow drugs as those move.
 */

const CLAY = /* glsl */ `
  uniform vec3 uEye;

  // Shadows lean toward teal and edges glow, like light passing through soft plastic.
  vec3 clay(vec3 base, vec3 normal, vec3 volume, vec3 world, float open) {
    vec3 view = normalize(uEye - world);
    vec3 key = normalize(vec3(-0.45, 0.80, 0.50));
    vec3 broad = normalize(normal + volume * 0.9);
    float lit = dot(broad, key) * 0.5 + 0.5;
    float detail = dot(normal, key) * 0.5 + 0.5;
    float sky = normal.y * 0.5 + 0.5;
    float light = (lit * 0.42 + detail * detail * 0.38 + sky * 0.20) * mix(0.55, 1.0, open);

    vec3 deep = base * base * vec3(0.80, 0.86, 0.87) + base * vec3(0.05, 0.08, 0.09);
    vec3 pale = mix(base, vec3(0.985, 0.99, 0.99), 0.62);
    vec3 color = mix(deep, base, smoothstep(0.12, 0.56, light));
    color = mix(color, pale, smoothstep(0.52, 0.98, light));

    float edge = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    color = mix(color, mix(base, vec3(0.93, 0.96, 0.96), 0.55), edge * 0.45 * open);
    color += pow(max(dot(normal, normalize(key + view)), 0.0), 20.0) * 0.05 * open;
    return color;
  }
`;

const BODIES = /* glsl */ `
  precision highp sampler2D;
  uniform sampler2D uBodies;
  vec4 body(float index) {
    return texelFetch(uBodies, ivec2(int(index + 0.5), 0), 0);
  }
`;

/**
 * Touching drugs melt together. Every vertex is pushed out to the smooth union of
 * its own sphere and its eight nearest neighbours, which fills the creases.
 */
const MELT = /* glsl */ `
  uniform sampler2D uTints;
  uniform sampler2D uNear;
  uniform float uMelt;

  struct Melt { float inside; vec3 outward; vec3 color; float covered; };

  Melt meltAt(int self, vec3 at) {
    vec4 own = body(float(self));
    vec4 tint = texelFetch(uTints, ivec2(self, 0), 0);
    vec3 away = at - own.xyz;
    float span = length(away);
    vec3 straight = away / span;
    float weight = exp(clamp((own.w - span) / uMelt, -14.0, 6.0));
    float wash = exp(clamp((own.w - span) / (uMelt * 2.4), -14.0, 6.0));
    float total = weight;
    float washed = wash;
    Melt melt;
    melt.outward = straight * weight;
    melt.color = tint.rgb * wash;
    melt.covered = 0.0;
    for (int k = 0; k < 8; k++) {
      float near = texelFetch(uNear, ivec2(self, k / 4), 0)[k % 4];
      if (near < 0.0) break;
      vec4 other = body(near);
      vec4 otherTint = texelFetch(uTints, ivec2(int(near + 0.5), 0), 0);
      float present = 1.0 - otherTint.a;
      away = at - other.xyz;
      span = length(away);
      away /= span;
      weight = exp(clamp((other.w - span) / uMelt, -14.0, 6.0)) * present;
      wash = exp(clamp((other.w - span) / (uMelt * 2.4), -14.0, 6.0)) * present;
      melt.outward += away * weight;
      melt.color += otherTint.rgb * wash;
      total += weight;
      washed += wash;
      melt.covered += max(dot(straight, -away), 0.0) * (other.w * other.w) / (span * span) * present;
    }
    melt.inside = uMelt * log(total);
    melt.outward /= total;
    melt.color /= washed;
    return melt;
  }
`;

export const drugVertex = /* glsl */ `
  ${BODIES}
  ${MELT}
  uniform vec2 uView;
  in float aDrug;
  flat out float vDrug;
  flat out vec3 vDisc; // where this drug lands on screen: center and radius in pixels
  out vec3 vWorld;

  void main() {
    int self = int(aDrug + 0.5);
    vec4 own = body(aDrug);
    vec3 at = own.xyz + position * own.w;
    if (texelFetch(uTints, ivec2(self, 0), 0).a < 0.5) {
      for (int step = 0; step < 2; step++) {
        Melt melt = meltAt(self, at);
        float slope = max(length(melt.outward), 0.45);
        at += normalize(melt.outward) * min(melt.inside / slope, own.w * 0.35);
      }
    }
    vec4 middle = projectionMatrix * viewMatrix * vec4(own.xyz, 1.0);
    vDisc = vec3(
      (middle.xy / middle.w * 0.5 + 0.5) * uView,
      own.w * projectionMatrix[1][1] / middle.w * 0.5 * uView.y
    );
    vDrug = aDrug;
    vWorld = at;
    gl_Position = projectionMatrix * viewMatrix * vec4(at, 1.0);
  }
`;

export const drugFragment = /* glsl */ `
  ${BODIES}
  ${MELT}
  ${CLAY}
  uniform float uPixel;
  uniform vec4 uReach;
  flat in float vDrug;
  flat in vec3 vDisc;
  in vec3 vWorld;
  out vec4 outColor;

  void main() {
    int self = int(vDrug + 0.5);
    vec4 tint = texelFetch(uTints, ivec2(self, 0), 0);
    vec3 volume = texelFetch(uNear, ivec2(self, 2), 0).xyz;
    float recede = tint.a;
    vec3 color;

    if (recede < 0.999) {
      Melt melt = meltAt(self, vWorld);
      float open = 1.0 - smoothstep(0.1, 1.7, melt.covered);
      color = clay(melt.color, normalize(melt.outward), volume, vWorld, open);
    }

    // Drugs outside the current view dissolve into a dust of square pixels.
    if (recede > 0.002) {
      vec2 grid = gl_FragCoord.xy / uPixel;
      vec2 cell = fract(grid) - 0.5;
      float rim = length((floor(grid) + 0.5) * uPixel - vDisc.xy) / vDisc.z;
      vec3 middle = body(vDrug).xyz - uReach.xyz;
      float ahead = dot(normalize(middle), normalize(uEye - uReach.xyz));
      float behind = 1.0 - smoothstep(0.2, 0.55, ahead);
      float size = mix(0.72, 0.37 * max(1.0 - rim * rim, 0.0) * behind, recede);
      if (max(abs(cell.x), abs(cell.y)) > size) discard;
      float height = clamp((vWorld.y - uReach.y) / uReach.w + 0.5, 0.0, 1.0);
      vec3 dust = mix(vec3(0.36, 0.87, 0.74), vec3(0.24, 0.86, 0.93), height);
      dust += (cell.y - cell.x) * 0.22;
      color = mix(color, dust, recede);
    }
    outColor = vec4(color, 1.0);
  }
`;

export const tubeFragment = /* glsl */ `
  ${CLAY}
  in vec3 vWorld;
  in vec3 vNormal;
  in vec3 vColor;
  out vec4 outColor;

  void main() {
    vec3 normal = normalize(vNormal);
    outColor = vec4(clay(vColor, normal, normal, vWorld, 1.0), 1.0);
  }
`;

/**
 * Tube vertices arrive as: position.x how far along (0 to 1), position.y the
 * angle around, normal.x how round the end cap is there, normal.y its offset.
 */
export const bondVertex = /* glsl */ `
  ${BODIES}
  uniform float uGrow;
  in vec2 aEnds;
  in vec4 aVia; // the point the bond bends toward, then its thickness
  in vec3 aColor;
  out vec3 vWorld;
  out vec3 vNormal;
  out vec3 vColor;

  void main() {
    vec3 from = body(aEnds.x).xyz;
    vec3 to = body(aEnds.y).xyz;
    float t = position.x * uGrow;
    vec3 center = mix(mix(from, aVia.xyz, t), mix(aVia.xyz, to, t), t);
    vec3 tangent = normalize(mix(aVia.xyz - from, to - aVia.xyz, t));
    vec3 side = cross(aVia.xyz - from, to - aVia.xyz);
    if (dot(side, side) < 0.01) side = cross(tangent, vec3(0.13, 0.31, 0.94));
    side = normalize(side);
    vec3 over = cross(side, tangent);
    vec3 around = (cos(position.y) * side + sin(position.y) * over) * normal.x + tangent * normal.y;

    vWorld = center + around * aVia.w;
    vNormal = around;
    vColor = aColor;
    gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
  }
`;

const STRAND = /* glsl */ `
  ${BODIES}
  uniform float uTwist;
  in vec2 aEnds;
  in vec3 aLook; // score, thickness, 1 when flagged

  const float TURNS_PER_UNIT = 0.047;
  const float WIDTH = 3.3;

  struct Path { vec3 start; vec3 axis; vec3 up; vec3 side; float turns; };

  Path strandPath() {
    vec4 from = body(aEnds.x);
    vec4 to = body(aEnds.y);
    vec3 axis = to.xyz - from.xyz;
    vec3 along = normalize(axis);
    vec3 reference = abs(along.z) > 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
    vec3 up = normalize(reference - along * dot(reference, along));
    Path path;
    path.start = from.xyz + along * (from.w + 0.9);
    path.axis = axis - along * (from.w + to.w + 1.8);
    path.up = up;
    path.side = cross(along, up);
    path.turns = TURNS_PER_UNIT * length(path.axis) / aLook.y;
    return path;
  }

  vec3 outwardAt(Path path, float t) {
    float angle = (t - 0.5) * 6.2832 * path.turns + uTwist + 0.9;
    return cos(angle) * path.up + sin(angle) * path.side;
  }

  vec3 railAt(Path path, float t, float rail) {
    float pinch = 0.62 + 0.38 * smoothstep(0.0, 0.2, t) * smoothstep(0.0, 0.2, 1.0 - t);
    return path.start + path.axis * t + outwardAt(path, t) * rail * WIDTH * aLook.y * pinch;
  }

  // Magenta where the strand leaves the first drug, coral where it reaches the second.
  vec3 strandColor(float t) {
    vec3 flagged = mix(vec3(0.82, 0.20, 0.62), vec3(0.95, 0.47, 0.68), smoothstep(0.0, 0.5, t));
    flagged = mix(flagged, vec3(0.97, 0.67, 0.53), smoothstep(0.45, 1.0, t));
    vec3 quiet = mix(vec3(0.76, 0.82, 0.83), vec3(0.70, 0.83, 0.83), t);
    return mix(quiet, flagged, aLook.z);
  }
`;

export const railVertex = /* glsl */ `
  ${STRAND}
  uniform float uGrow;
  in float aRail;
  out vec3 vWorld;
  out vec3 vNormal;
  out vec3 vColor;

  void main() {
    Path path = strandPath();
    float t = position.x * uGrow;
    vec3 center = railAt(path, t, aRail);
    vec3 tangent = normalize(railAt(path, t + 0.01, aRail) - railAt(path, t - 0.01, aRail));
    vec3 outward = outwardAt(path, t);
    vec3 side = normalize(cross(tangent, outward));
    vec3 over = cross(side, tangent);
    vec3 around = (cos(position.y) * side + sin(position.y) * over) * normal.x + tangent * normal.y;

    vWorld = center + around * 0.74 * aLook.y;
    vNormal = around;
    vColor = strandColor(t);
    gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
  }
`;

/** Each rung is two half-rungs. They meet in the middle when the rung is closed. */
export const rungVertex = /* glsl */ `
  ${STRAND}
  uniform float uGrow;
  uniform float uClose;
  uniform float uRungs;
  in vec2 aRung; // step along the strand, which rail it hangs from
  out vec3 vWorld;
  out vec3 vNormal;
  out vec3 vColor;

  void main() {
    Path path = strandPath();
    float t = (aRung.x + 0.5) / uRungs;
    float scored = step(aRung.x + 0.5, aLook.x * uRungs);
    float turn = aRung.x / uRungs;
    float closed = scored * smoothstep(turn, turn + 0.18, uClose * 1.18);
    float shown = smoothstep(t, t + 0.06, uGrow * 1.06);

    vec3 root = railAt(path, t, aRung.y);
    vec3 middle = railAt(path, t, 0.0);
    vec3 tip = mix(root, middle, mix(0.5, 1.02, closed) * shown);
    vec3 along = normalize(middle - root);
    vec3 side = normalize(cross(along, path.axis));
    vec3 over = cross(side, along);
    vec3 around = (cos(position.y) * side + sin(position.y) * over) * normal.x + along * normal.y;

    vWorld = mix(root, tip, position.x) + around * 0.44 * aLook.y * shown;
    vNormal = around;
    vColor = strandColor(t);
    gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
  }
`;

/** A soft hexagon, the shape of a benzene ring, that marks the drugs someone picked. */
export const ringVertex = /* glsl */ `
  ${BODIES}
  uniform float uGrow;
  uniform vec3 uEye;
  in float aDrug;
  out vec3 vWorld;
  out vec3 vNormal;
  out vec3 vColor;

  void main() {
    vec4 self = body(aDrug);
    mat3 facing = transpose(mat3(viewMatrix));
    float size = self.w * mix(0.9, 1.36, uGrow);
    vec3 forward = normalize(uEye - self.xyz) * self.w * 0.7;
    vWorld = self.xyz + forward + facing * position * size;
    vNormal = facing * normal;
    vColor = vec3(0.75, 0.86, 0.20);
    gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
  }
`;
