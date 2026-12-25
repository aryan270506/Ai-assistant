attribute vec4 seeds;
uniform float clockTime, spin, energy, motion, dotScale, sphereScale, ripple;
uniform float listening, thinking, speaking, sleeping, fault;
uniform float success, offline, research, scan;
uniform float levels[8];
uniform vec3 tint;
varying vec3 lightColor;

mat2 turn(float angle) {
  float c = cos(angle), s = sin(angle);
  return mat2(c, s, -s, c);
}

void main() {
  vec3 p = position;
  float t = clockTime;
  float phase = seeds.x;
  float beat = levels[int(seeds.w)];
  float voice = energy * 0.55 + beat * 0.9;
  float swirl = sin(p.y * 5.0 - t * 1.8) * 0.52 + 0.55 * p.y;
  p.xz = turn(spin + (thinking + research * 0.75) * swirl * motion) * p.xz;
  p.yz = turn(0.21 * sin(spin * 0.63) + 0.11) * p.yz;

  // Evaluate motion from immutable rest positions so displacements never drift.
  float localTime = t * (0.54 + seeds.y * 0.58) + phase;
  vec3 drift = vec3(sin(localTime + p.y), cos(localTime * 0.81 + p.z),
                    sin(0.74 * localTime + phase));
  float wave = sin(7.0 * p.y + 3.2 * p.z - t * 1.55 + 1.6 * p.x);
  float echo = sin(10.0 * length(p.xy) - t * 3.5 + 0.3 * phase);
  float vocalWave = sin(10.0 * p.y + 3.0 * p.x - 6.0 * t + phase * 0.32);
  float pulse = 0.5 + 0.5 * sin(t * 3.6);
  float breath = 0.018 * sin(t * 1.04);
  float expansion = breath + wave * 0.029 + 0.013 * sin(localTime);
  expansion += thinking * (0.047 * wave - 0.088 + 0.035 * sin(2.4 * t));
  // Give each point its own response and a sideways path through the wave.
  float response = 0.45 + 1.45 * seeds.z * seeds.z;
  float lift = response * (voice * (0.13 + 0.10 * vocalWave + speaking * 0.045 * echo)
                          + ripple * 0.10);
  p.xy += motion * lift * (p.xy * vec2(1.28, 0.85) + 0.36 * drift.xy);
  expansion += research * 0.065 * wave + success * 0.06 * pulse;
  expansion += ripple * 0.072 * echo + fault * pulse * 0.034;
  p *= 1.0 + expansion * motion;
  p += drift * (0.021 + 0.024 * voice) * motion;
  p.y += motion * 0.031 * sin(5.5 * p.x - t * 0.83 + p.z * 3.0);
  p.y += 0.038 * sin(4.0 * p.y + p.x * 2.5 - t * 0.45) * motion;
  float perspective = 1.0 / (1.0 - p.z * 0.125);
  gl_Position = vec4(p.xy * sphereScale * perspective, 0.0, 1.0);

  // Opaque-looking points in front, scattered silver dust across the far side.
  float horizon = 0.031 * sin(5.2 * p.x + t * 0.31) + 0.04 * cos(4.5 * p.y - spin);
  float depth = smoothstep(0.093, 0.277, p.z + horizon);
  float shade = smoothstep(-1.02, -0.27, p.y + 0.09 * sin(p.x * 6.0 + t * 0.36));
  float shimmer = 0.96 + 0.04 * sin(2.1 * localTime);
  float luminosity = mix(0.025, 1.0, depth) * mix(0.29, 1.0, shade);
  luminosity *= (0.505 + 0.49 * seeds.z) * shimmer;
  luminosity *= 1.0 + 0.24 * listening + 0.3 * speaking + 0.62 * voice + 0.25 * ripple;
  luminosity *= 1.0 - sleeping * 0.79;
  vec3 color = mix(tint, vec3(0.72,0.91,1.0), pow(seeds.y, 9.0) * 0.46);
  color = mix(color, vec3(0.19,0.88,1.0), listening * (0.25 + 0.72 * seeds.y));
  color = mix(color, vec3(0.23,0.53,1.0), thinking * (0.57 + 0.43 * seeds.z));
  color = mix(color, vec3(0.18,0.92,1.0), speaking * (0.16 + 0.76 * seeds.z));
  color = mix(color, vec3(1.0,0.25,0.26), fault * (0.64 + 0.36 * pulse));
  color = mix(color, vec3(0.21,0.97,1.0), research * (0.68 + 0.31 * wave));
  color = mix(color, vec3(0.19,1.0,0.53), success);
  color = mix(color, vec3(1.0,0.60,0.17), offline);
  luminosity += scan * depth * 0.8 * smoothstep(0.88,1.0,cos(6.0*p.y-3.0*t));
  lightColor = color * luminosity;
  gl_PointSize = max(1.0, dotScale * (0.70 + seeds.y * 0.50) * (0.88 + 0.17 * depth)
                         * (1.0 + 0.16 * voice) * perspective);
}
