# Bad Apple al Óleo

Efecto artístico en tiempo real que repinta la imagen de la cámara como una **pintura al óleo**. La silueta del video *Bad Apple!!* decide, píxel a píxel, qué paleta se usa: la de *Gray Tree* (P. Mondrian, 1911) para la silueta, o la de *Little Bay at La Ciotat* (G. Braque, 1907) para el fondo.

El mismo efecto se ejecuta con dos pipelines, para comparar el rendimiento de la CPU y de la GPU:

- **CPU:** OpenCV con `cv::Mat`.
- **GPU:** API transparente de OpenCV (T-API) con `cv::UMat` y OpenCL.

Funciona en una **aplicación de escritorio** con visualización 3D en VTK (`cv::viz`) y en una **aplicación Android** con JNI y C++ nativo.

Proyecto Integrador, Parte I, de Visión Artificial (Universidad Politécnica Salesiana, octubre 2026 – febrero 2027).

- **Video (inglés):** https://youtu.be/x2DjH4htl00

![Cámara (izquierda) y efecto (derecha)](docs/ejemplo.jpg)

## Cómo funciona

El efecto está en [`comun/Efecto.hpp`](comun/Efecto.hpp). Se escribe una sola vez como plantilla de C++ (`aplicarAcuarela<M>`) y se instancia con `M = cv::Mat` para la CPU y con `M = cv::UMat` para la GPU. Por eso los dos pipelines ejecutan exactamente las mismas operaciones.

| Paso | Qué hace | Funciones de OpenCV |
|---|---|---|
| 0. Máscara | Binariza el cuadro de Bad Apple y suaviza su borde | `threshold`, `sepFilter2D` (gaussiana) |
| 1. Reducción de ruido | Filtro bilateral N veces, a media resolución | `bilateralFilter` |
| 2. Paletas | Transferencia de color de Reinhard en el espacio Lab, mezclada con la máscara | `cvtColor`, `meanStdDev`, aritmética |
| 3. Manchas de óleo | Filtro de Kuwahara (4 cuadrantes) y suavizado leve | `boxFilter`, `compare`, `sepFilter2D` |
| 4. Borde | **Kernel propio**: diferencia de gaussianas, `K = G(σ) − G(2σ)` | `filter2D` |
| 5. Pigmento | Oscurece el color en el borde: `C' = C·(1 − f·borde)` | aritmética |
| 6. Relieve | La luminancia hace de altura; Sobel da la pendiente y una luz da sombra y brillo | `Sobel`, aritmética |

Los filtros vistos en clase son el gaussiano, el bilateral, el de caja y Sobel, junto con la umbralización y la conversión entre espacios de color. El kernel propio suma cero, así que no responde en zonas planas. Además aproxima un laplaciano de gaussiana con el signo invertido, por lo que detecta el borde de cada mancha.

![Las 8 etapas del pipeline](docs/etapas.png)

## Estructura

```
comun/Efecto.hpp            efecto compartido (escritorio y Android)
escritorio/                 aplicación de escritorio
  Principal.cpp             cámara, benchmark CPU/GPU, cubo VTK, panel de etapas, métricas
  Metricas.hpp              RAM, % de CPU, CPU por cuadro, uso de GPU (nvidia-smi)
  Audio.hpp                 reproduce la canción con ffplay
  graficar_metricas.py      genera las gráficas a partir del CSV de métricas
android/                    aplicación Android (Kotlin + JNI + C++)
recursos/                   video Bad Apple, audio y los dos cuadros
resultados/                 CSV y gráficas de las mediciones (PC y Pixel 8)
docs/                       imágenes de este README
```

## Escritorio

**Requisitos:** OpenCV 4 compilado con los módulos `viz` (VTK) y OpenCL, CMake 3.16 o superior, y `ffplay` para el audio (opcional).

```bash
cd escritorio
mkdir -p build && cd build
cmake ..          # si hace falta: -DOpenCV_DIR=/ruta/a/opencv/lib/cmake/opencv4
make
./vision.bin                  # cámara 0
./vision.bin 1                # cámara 1
./vision.bin video.mp4        # un archivo de video en lugar de la cámara
./vision.bin --sin-audio      # sin la canción
```

- **Ventana VTK:** muestra un cubo giratorio con el resultado, la cámara, Bad Apple y la respuesta del kernel propio, más las métricas en vivo.

  ![Cubo VTK: resultado y kernel propio DoG, con las métricas en vivo](docs/cubo_vtk.png)

- **Ventana "Controles":** tiene los sliders.
  - Modo: CPU, GPU o ambos.
  - Bilateral d y sus pasadas.
  - Kernel DoG.
  - Bordes, radio de Kuwahara, relieve, contraste y croma.
  - Panel de etapas: abre una segunda escena VTK con las 8 etapas.
- **Teclas,** con la ventana "Controles" activa: `m` cambia de modo, `espacio` activa o detiene la rotación, y `q` o `ESC` salen.
- **Métricas:** cada ejecución guarda un CSV `metricas_AAAAMMDD_HHMMSS.csv`. Las gráficas se generan con `python3 escritorio/graficar_metricas.py <archivo.csv>`.

## Android

![Aplicación Android](docs/android.png)

- **Requisitos:** Android Studio (NDK y CMake del SDK) y OpenCV para Android **compilado con OpenCL**, porque el SDK oficial no lo incluye. Se compiló OpenCV 4 para `arm64-v8a` con los módulos core, imgproc, imgcodecs y videoio.
- **Configurar la ruta de OpenCV:** antes de compilar, define `OPENCV_ANDROID_DIR=/ruta/a/opencv-android/sdk/native/jni`.
- **Compilar e instalar:** abre la carpeta `android/` en Android Studio, o ejecuta `./gradlew assembleDebug`. Se probó en un Google Pixel 8 (GPU Mali-G715, OpenCL 3.0).
- **En la app:** muestra la cámara original y el resultado o una etapa intermedia, los mismos controles y las métricas: ms de CPU y GPU, FPS, RAM y CPU por cuadro.

## Resultados

Mediana del tiempo por cuadro a 640×480, con los valores por defecto (bilateral d = 9, 3 pasadas):

| | CPU (`Mat`) | GPU (`UMat` + OpenCL) |
|---|---|---|
| PC, RTX 3050, d = 9 | 17.8 ms | **3.3 ms** (×5.4) |
| PC, RTX 3050, d = 31 | 113.8 ms · 8.1 FPS | **6.0 ms · 30 FPS** (×19) |
| Pixel 8, Mali-G715, d = 9 | **42.8 ms** | 47.8 ms |
| Pixel 8, Mali-G715, d = 31 | 218 ms | **104 ms** (×2.1) |

- **En la PC la GPU acelera de 5 a 19 veces.** Cuando la CPU ya no alcanza el ritmo de la cámara, la GPU sí lo mantiene.
- **En el teléfono, con kernels pequeños, la CPU es algo más rápida.** La GPU móvil comparte la memoria con la CPU, y cada operación OpenCL tiene un costo fijo alto.
- **Aun así, la GPU usa un 22 % menos de CPU por cuadro, y gana al saturar el filtro bilateral.**

| PC (RTX 3050) | Pixel 8 (Mali-G715) |
|---|---|
| ![Escalado en PC](resultados/escritorio/graficas_20261130_154221/3_escalado_bilateral.png) | ![Escalado en Pixel 8](resultados/android/graficas_20261130_153447/3_escalado_bilateral.png) |

## Referencias

- C. Tomasi y R. Manduchi, "Bilateral filtering for gray and color images", ICCV, 1998.
- E. Reinhard et al., "Color transfer between images", IEEE Computer Graphics and Applications, 2001.
- M. Kuwahara et al., "Processing of RI-angiocardiographic images", *Digital Processing of Biomedical Images*, 1976.
- D. Marr y E. Hildreth, "Theory of edge detection", Proc. R. Soc. Lond. B, 1980.
- J. F. Blinn, "Simulation of wrinkled surfaces", SIGGRAPH, 1978.

## Créditos

- **Autoría:** trabajo individual. El código parte de las prácticas de la asignatura de Visión Artificial del docente Vladimir Robles Bykbaev.
- **Uso de IA:** el asistente Claude (Anthropic) se usó como apoyo en el código, el perfilado y la documentación.
- **Inspiración:** la comunidad de *Bad Apple!!* y la galería de estilización de G'MIC.
- **Recursos de uso académico:** el video musical "Bad Apple!!" (Alstroemeria Records) y las obras *Gray Tree* (Mondrian) y *Little Bay at La Ciotat* (Braque).
