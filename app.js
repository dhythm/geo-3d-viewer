'use strict';

(() => {
  const byId = id => document.getElementById(id);
  const canvas = byId('terrain');
  const status = byId('status');
  const marker = byId('marker');
  const retry = byId('retry');
  const snow = byId('snow'), snowline = byId('snowline');
  const zoom = 12, tiles = 4, pixels = 256, size = tiles * pixels, resolution = 192;
  const latitude = 35.3606 * Math.PI / 180;
  const summitX = (138.7274 + 180) / 360 * 2 ** zoom;
  const summitY = (1 - Math.asinh(Math.tan(latitude)) / Math.PI) / 2 * 2 ** zoom;
  const west = Math.round(summitX - tiles / 2), north = Math.round(summitY - tiles / 2);
  const summitU = (summitX - west) / tiles, summitV = (summitY - north) / tiles;
  const meters = 2 * Math.PI * 6378137 * Math.cos(latitude) * tiles / 2 ** zoom;
  const heights = new Float32Array(size * size);
  let yaw = -0.38, pitch = 0.47, magnification = 1, summitHeight = 0;
  let indexCount = 0, textureReady = false, previousTime = 0, activeLoad;
  let gl, program, matrixLocation, heightLocation, texture;
  let snowLocation, snowlineLocation;
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

  function report(text, failed = false) {
    byId('message').textContent = text;
    status.hidden = false;
    retry.hidden = !failed;
  }

  function initGL() {
    gl = canvas.getContext('webgl', {alpha: true, antialias: true});
    if (!gl) throw new Error('WebGL を利用できません');
    program = gl.createProgram();
    const shaders = [[gl.VERTEX_SHADER, `
      attribute vec3 position;
      attribute vec2 gradient;
      uniform mat4 view;
      uniform float factor;
      uniform float metersPerUnit;
      varying mediump float elevation;
      varying mediump vec3 terrainNormal;
      varying vec2 uv;
      varying float light;
      void main() {
        vec3 normal = normalize(vec3(-gradient.x * factor, 1., -gradient.y * factor));
        elevation = position.y * metersPerUnit;
        terrainNormal = vec3(-gradient.x, 1., -gradient.y);
        light = .73 + .36 * max(dot(normal, normalize(vec3(-.55, .8, -.35))), 0.);
        uv = (position.xz + 1.) * .5;
        gl_Position = view * vec4(position.x, position.y * factor, position.z, 1.);
      }`], [gl.FRAGMENT_SHADER, `
      precision mediump float;
      uniform sampler2D surface;
      uniform bool snowEnabled;
      uniform float snowline;
      varying mediump float elevation;
      varying mediump vec3 terrainNormal;
      varying vec2 uv;
      varying float light;
      void main() {
        vec3 color = texture2D(surface, uv).rgb;
        if (snowEnabled) {
          float altitudeMask = smoothstep(snowline, snowline + 400., elevation);
          float slopeMask = smoothstep(.55, .93, normalize(terrainNormal).y);
          color = mix(color, vec3(.90, .94, .98), .92 * altitudeMask * slopeMask);
        }
        gl_FragColor = vec4(color * light, 1.);
      }`]];
    for (const [type, source] of shaders) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error('シェーダーの初期化に失敗しました');
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('描画プログラムの初期化に失敗しました');
    gl.useProgram(program);
    matrixLocation = gl.getUniformLocation(program, 'view');
    heightLocation = gl.getUniformLocation(program, 'factor');
    gl.uniform1f(gl.getUniformLocation(program, 'metersPerUnit'), meters / 2);
    snowLocation = gl.getUniformLocation(program, 'snowEnabled');
    snowlineLocation = gl.getUniformLocation(program, 'snowline');
    texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    for (const axis of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, axis, gl.CLAMP_TO_EDGE);
    gl.enable(gl.DEPTH_TEST);
  }

  function sample(u, v) {
    const column = clamp(u * size - 0.5, 0, size - 1), row = clamp(v * size - 0.5, 0, size - 1);
    const left = Math.floor(column), top = Math.floor(row), right = Math.min(left + 1, size - 1);
    const bottom = Math.min(top + 1, size - 1);
    const line = at => heights[at * size + left] * (1 - column + left) + heights[at * size + right] * (column - left);
    return line(top) * (1 - row + top) + line(bottom) * (row - top);
  }

  function buildMesh() {
    const vertices = new Float32Array(resolution ** 2 * 5);
    const indices = new Uint16Array((resolution - 1) ** 2 * 6);
    const step = 1 / (resolution - 1);
    let count = 0;
    for (let row = 0; row < resolution; row++) {
      for (let col = 0; col < resolution; col++) {
        const u = col * step, v = row * step, index = row * resolution + col;
        const slopeX = (sample(u + step, v) - sample(u - step, v)) / (2 * step * meters);
        const slopeZ = (sample(u, v + step) - sample(u, v - step)) / (2 * step * meters);
        vertices.set([2*u-1, sample(u,v)*2/meters, 2*v-1, slopeX, slopeZ], index * 5);
        if (row < resolution - 1 && col < resolution - 1) {
          indices.set([index, index+resolution, index+1, index+1, index+resolution, index+resolution+1], count);
          count += 6;
        }
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    for (const [name, components, offset] of [['position', 3, 0], ['gradient', 2, 12]]) {
      const location = gl.getAttribLocation(program, name);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, components, gl.FLOAT, false, 20, offset);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    indexCount = count;
    summitHeight = sample(summitU, summitV) * 2 / meters;
  }

  async function load(layer) {
    activeLoad?.abort();
    const controller = new AbortController();
    activeLoad = controller;
    const needsDEM = !indexCount;
    const total = needsDEM ? 32 : 16;
    let completed = 0;
    const progress = () => report(`タイル読み込み中　${completed} / ${total}`);
    progress();
    const mosaic = document.createElement('canvas');
    mosaic.width = mosaic.height = size;
    const surface = mosaic.getContext('2d');
    const tile = document.createElement('canvas');
    tile.width = tile.height = pixels;
    const decoder = tile.getContext('2d', {willReadFrequently: true});
    const jobs = [];
    for (const kind of needsDEM ? ['dem_png', layer] : [layer]) {
      for (let row = 0; row < tiles; row++) for (let col = 0; col < tiles; col++) jobs.push({kind, row, col});
    }
    async function worker() {
      while (jobs.length && !controller.signal.aborted) {
        const {kind, row, col} = jobs.shift();
        const path = `${kind}/${zoom}/${west+col}/${north+row}.${kind === 'seamlessphoto' ? 'jpg' : 'png'}`;
        const response = await fetch(`https://cyberjapandata.gsi.go.jp/xyz/${path}`, {signal: controller.signal});
        if (!response.ok) throw new Error(`${path} (${response.status})`);
        const bitmap = await createImageBitmap(await response.blob(), {colorSpaceConversion: 'none'});
        try {
          if (controller.signal.aborted) return;
          if (bitmap.width !== pixels || bitmap.height !== pixels) throw new Error(path);
          if (kind === 'dem_png') {
            decoder.drawImage(bitmap, 0, 0);
            const {data} = decoder.getImageData(0, 0, pixels, pixels);
            for (let line = 0; line < pixels; line++) for (let pixel = 0; pixel < pixels; pixel++) {
              const offset = (line * pixels + pixel) * 4;
              const value = data[offset]*65536 + data[offset+1]*256 + data[offset+2];
              heights[(row*pixels+line)*size+col*pixels+pixel] = value === 8388608 ? 0 : (value > 8388608 ? value-16777216 : value)*0.01;
            }
          } else surface.drawImage(bitmap, col*pixels, row*pixels);
          completed++;
          progress();
        } finally { bitmap.close(); }
      }
    }
    try {
      await Promise.all(Array.from({length: 6}, worker));
      if (controller.signal.aborted) return;
      if (needsDEM) buildMesh();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, mosaic);
      gl.generateMipmap(gl.TEXTURE_2D);
      textureReady = true;
      status.hidden = true;
    } catch (error) {
      if (controller.signal.aborted) return;
      controller.abort();
      console.error(error);
      report('タイルを表示できません。通信を確認して再読み込みしてください。', true);
    }
  }

  function render(time) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    const density = Math.min(window.devicePixelRatio || 1, 2);
    const bufferWidth = Math.round(width*density), bufferHeight = Math.round(height*density);
    if (canvas.width !== bufferWidth || canvas.height !== bufferHeight) {
      canvas.width = bufferWidth; canvas.height = bufferHeight;
      gl.viewport(0, 0, bufferWidth, bufferHeight);
    }
    if (textureReady && byId('spin').checked && !pointers.size) yaw += Math.min(time-previousTime, 100)*0.00012;
    previousTime = time;
    if (textureReady && width && height) {
      const scale = Math.min(width/1.49, height/0.64)*0.92*magnification;
      const horizontal = scale/width, vertical = scale/height;
      const cosine = Math.cos(yaw), sine = Math.sin(yaw), up = Math.sin(pitch), front = Math.cos(pitch);
      const matrix = new Float32Array([
        cosine*horizontal, sine*up*vertical, sine*front/4, 0,
        0, front*vertical, -up/4, 0,
        sine*horizontal, -cosine*up*vertical, -cosine*front/4, 0,
        0, -0.09*vertical, 0, 1
      ]);
      const factor = Number(byId('height').value);
      gl.uniformMatrix4fv(matrixLocation, false, matrix);
      gl.uniform1f(heightLocation, factor);
      gl.uniform1i(snowLocation, snow.checked ? 1 : 0);
      gl.uniform1f(snowlineLocation, snowline.valueAsNumber);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0);
      const east = summitU*2-1, south = summitV*2-1;
      const projected = axis => matrix[axis]*east + matrix[4+axis]*summitHeight*factor + matrix[8+axis]*south + matrix[12+axis];
      marker.style.left = `${(1+projected(0))*50}%`;
      marker.style.top = `${(1-projected(1))*50}%`;
      marker.hidden = false;
    }
    requestAnimationFrame(render);
  }

  const pointers = new Map();
  const distance = () => {
    const [first, second] = pointers.values();
    return Math.hypot(first.x-second.x, first.y-second.y);
  };
  const zoomBy = ratio => { magnification = clamp(magnification*ratio, 0.5, 3); };
  const tilt = amount => { pitch = clamp(pitch+amount, 0.13, Math.PI/2-0.02); };
  canvas.onpointerdown = event => {
    if (event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, {x:event.clientX, y:event.clientY});
  };
  canvas.onpointermove = event => {
    const prior = pointers.get(event.pointerId);
    if (!prior) return;
    const oldDistance = pointers.size === 2 ? distance() : 0;
    pointers.set(event.pointerId, {x:event.clientX, y:event.clientY});
    if (pointers.size === 1) {
      yaw += (event.clientX-prior.x)*0.008;
      tilt((event.clientY-prior.y)*0.006);
    } else if (oldDistance > 1) zoomBy(distance()/oldDistance);
  };
  canvas.onpointerup = canvas.onpointercancel = canvas.onlostpointercapture = event => pointers.delete(event.pointerId);
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    zoomBy(Math.exp(-clamp(event.deltaY*(event.deltaMode ? 16 : 1), -200, 200)*0.0015));
  }, {passive:false});
  canvas.onkeydown = event => {
    switch (event.key) {
      case 'ArrowLeft': yaw -= 0.1; break;
      case 'ArrowRight': yaw += 0.1; break;
      case 'ArrowUp': tilt(0.07); break;
      case 'ArrowDown': tilt(-0.07); break;
      case '+': case '=': zoomBy(1.1); break;
      case '-': zoomBy(1/1.1); break;
      default: return;
    }
    event.preventDefault();
  };
  byId('height').oninput = event => { byId('factor').value = `${Number(event.target.value).toFixed(1)}×`; };
  snow.onchange = () => { snowline.disabled = !snow.checked; };
  snowline.oninput = () => { byId('snowlineValue').value = `${snowline.valueAsNumber.toLocaleString('ja-JP')} m`; };
  try {
    initGL();
    const reload = () => load(document.querySelector('input[name=layer]:checked').value);
    for (const radio of document.querySelectorAll('input[name=layer]')) radio.onchange = reload;
    retry.onclick = reload;
    reload();
    requestAnimationFrame(render);
  } catch (error) { report(`${error.message}。WebGL 対応ブラウザで開いてください。`); }
})();
