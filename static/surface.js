// A height function as a surface, in WebGL: the flat picture, whatever it
// shows, laid over the heights. Seen from straight above it is that picture.
class Surface {
  constructor() {
    this.canvas = document.createElement("canvas");
    const gl = this.gl = this.canvas.getContext("webgl2", { antialias: true });
    if (!gl) throw new Error("no WebGL here");
    const compile = (type, text) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, "#version 300 es\n" + text);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
        throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = this.program = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, `
      in vec3 at; in vec2 slope;          // in units of the side; z up
      uniform vec2 turn, tilt, scale, shift; uniform float relief;
      out vec2 where; out float light;
      void main() {
        where = at.xy + 0.5;
        vec2 q = vec2(turn.x * at.x - turn.y * at.y, turn.y * at.x + turn.x * at.y);
        float z = at.z * relief;
        // y goes down the picture; from above at tilt 0
        vec2 seen = vec2(q.x, q.y * tilt.x - z * tilt.y);
        gl_Position = vec4(seen.x * scale.x + shift.x, shift.y - seen.y * scale.y,
                           -(q.y * tilt.y + z * tilt.x) * 0.3, 1.0);
        vec3 up = normalize(vec3(-slope * relief, 1.0));
        vec3 n = vec3(turn.x * up.x - turn.y * up.y, turn.y * up.x + turn.x * up.y, up.z);
        // as it is when seen from above, and shaded as it is tilted
        float lit = 0.35 + 0.75 * max(0.0, dot(n, normalize(vec3(-0.5, -0.6, 0.8))));
        light = mix(1.0, lit, min(1.0, 2.0 * tilt.y));
      }`));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, `
      precision highp float;
      in vec2 where; in float light; uniform sampler2D picture; out vec4 colour;
      void main() { colour = vec4(texture(picture, where).rgb * light, 1.0); }`));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS))
      throw new Error(gl.getProgramInfoLog(p));
    gl.useProgram(p);
    this.points = gl.createBuffer();
    this.order = gl.createBuffer();
    this.picture = gl.createTexture();
    this.uniform = Object.fromEntries(["turn", "tilt", "scale", "shift", "relief"]
      .map(k => [k, gl.getUniformLocation(p, k)]));
  }

  // z(i, j) at the (n + 1)^2 corners; inside(i, j): whether that face is there.
  shape(n, z, inside) {
    const gl = this.gl, step = Math.ceil(n / 512), m = Math.floor(n / step) + 1;
    const at = k => Math.min(n, k * step), Z = new Float32Array(m * m);
    let lo = Infinity, hi = -Infinity;
    for (let u = 0; u < m; u++)
      for (let v = 0; v < m; v++) {
        const h = z(at(u), at(v));
        Z[u * m + v] = h;
        if (inside(Math.min(n - 1, at(u)), Math.min(n - 1, at(v)))) {
          lo = Math.min(lo, h); hi = Math.max(hi, h);
        }
      }
    const unit = 1 / Math.max(1e-9, hi - lo), mid = (hi + lo) / 2;
    for (let k = 0; k < Z.length; k++) Z[k] = (Z[k] - mid) * unit;
    // Slopes for the light, over a little distance: neighbours differ by one,
    // up or down, wherever they are, and would only give a grain.
    const r = Math.max(1, Math.round(m / 60));
    const data = new Float32Array(5 * m * m);
    for (let u = 0; u < m; u++)
      for (let v = 0; v < m; v++) {
        const k = u * m + v, u0 = Math.max(0, u - r), u1 = Math.min(m - 1, u + r);
        const v0 = Math.max(0, v - r), v1 = Math.min(m - 1, v + r);
        const across = (Z[u0 * m + v1] + Z[u * m + v1] + Z[u1 * m + v1]
                      - Z[u0 * m + v0] - Z[u * m + v0] - Z[u1 * m + v0]) / 3;
        const down = (Z[u1 * m + v0] + Z[u1 * m + v] + Z[u1 * m + v1]
                    - Z[u0 * m + v0] - Z[u0 * m + v] - Z[u0 * m + v1]) / 3;
        data.set([at(v) / n - 0.5, at(u) / n - 0.5, Z[k],
                  across * n / (at(v1) - at(v0)), down * n / (at(u1) - at(u0))], 5 * k);
      }
    const order = [];
    for (let u = 0; u + 1 < m; u++)
      for (let v = 0; v + 1 < m; v++) {
        if (!inside(at(u), at(v)) || !inside(at(u + 1) - 1, at(v + 1) - 1)) continue;
        const k = u * m + v;
        order.push(k, k + 1, k + m, k + 1, k + m + 1, k + m);
      }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.points);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    for (const [name, size, from] of [["at", 3, 0], ["slope", 2, 12]]) {
      const a = gl.getAttribLocation(this.program, name);
      gl.enableVertexAttribArray(a);
      gl.vertexAttribPointer(a, size, gl.FLOAT, false, 20, from);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.order);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(order), gl.DYNAMIC_DRAW);
    this.count = order.length;
  }

  paint(picture) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.picture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, picture);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }

  // Angles in degrees; side: of the picture, in pixels.
  draw(width, height, { turn, tilt, relief }, side) {
    const gl = this.gl, c = this.canvas, u = this.uniform, rad = Math.PI / 180;
    if (c.width !== width || c.height !== height) { c.width = width; c.height = height; }
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.uniform2f(u.turn, Math.cos(turn * rad), Math.sin(turn * rad));
    gl.uniform2f(u.tilt, Math.cos(tilt * rad), Math.sin(tilt * rad));
    gl.uniform2f(u.scale, 2 * side / width, 2 * side / height);
    gl.uniform2f(u.shift, 0, 0);
    gl.uniform1f(u.relief, relief);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
    return c;
  }
}
