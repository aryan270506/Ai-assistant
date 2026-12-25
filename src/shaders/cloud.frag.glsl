varying vec3 lightColor;

void main() {
  vec2 offset = gl_PointCoord * 2.0 - 1.0;
  float r = length(offset);
  float core = 1.0 - smoothstep(0.045, 0.64, r);
  float halo = 0.14 * exp(-4.2 * r * r);
  vec3 rgb = lightColor * min(1.0, core + halo);
  gl_FragColor = vec4(rgb, max(rgb.r, max(rgb.g, rgb.b)));
}
