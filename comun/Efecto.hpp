// =============================================================================
//  Efecto.hpp  -  "Bad Apple al Óleo" (código compartido Escritorio / Android)
//
//  Cada frame de la cámara se repinta como un ÓLEO: manchas de color planas,
//  pinceladas que siguen las formas y relieve de pintura espesa iluminado.
//  Un frame del video "Bad Apple!!" (blanco y negro, 1 bit) se usa como
//  MÁSCARA para elegir la paleta de colores de cada píxel:
//      silueta negra  -> paleta de "Gray Tree"              (P. Mondrian, 1911)
//      fondo blanco   -> paleta de "Little Bay at La Ciotat" (G. Braque, 1907)
//
//  El pipeline se escribe UNA sola vez como plantilla y se instancia con:
//      cv::Mat   -> pipeline CPU tradicional
//      cv::UMat  -> pipeline GPU con la API Transparente (T-API / OpenCL)
//
//  Pipeline (por frame):
//   0. Máscara Bad Apple      : cvtColor + threshold + gaussiana separable
//   1. Reducción de ruido     : resize + bilateralFilter xN + medianBlur
//   2. Paletas de los cuadros : transferencia de color de Reinhard en Lab
//   3. Manchas de óleo        : filtro de Kuwahara (4 cuadrantes, boxFilter)
//   4. Dirección del pincel   : Sobel -> tensor de estructura -> ángulo
//      (3, 4 y 5 a media resolución: el trazo es grueso y cuesta 4 veces menos)
//         θ = ½·atan2(2·Jxy, Jxx − Jyy) + 90°   (tangente a los bordes)
//   5. Pinceladas             : convolución a lo largo de la tangente (LIC)
//         con remap: arrastra el color y estira un ruido en trazos
//   6. Borde de cada mancha   : KERNEL PROPIO DoG (filter2D)
//   6b. Dibujo previo a lápiz : el mismo KERNEL PROPIO sobre la cámara ecualizada
//   7. Densidad de pigmento   : C' = C - (C - C^2)(d - 1),  d = 1 + borde + lápiz
//   8. Relieve (impasto)      : altura h = trazos + luminancia;
//         normal ∝ (−∂h/∂x, −∂h/∂y, 1) con Sobel, luz difusa + brillo especular
//
//  Referencias:
//   - M. Kuwahara, K. Hachimura, S. Eiho, M. Kinoshita. "Processing of
//     RI-angiocardiographic images". Digital Processing of Biomedical Images, 1976.
//   - J. E. Kyprianidis, H. Kang, J. Döllner. "Image and video abstraction by
//     anisotropic Kuwahara filtering". Computer Graphics Forum, 2009.
//   - M. Kass, A. Witkin. "Analyzing oriented patterns". CVGIP, 1987.
//   - B. Cabral, L. Leedom. "Imaging vector fields using line integral
//     convolution". SIGGRAPH 1993.
//   - E. Reinhard, M. Ashikhmin, B. Gooch, P. Shirley. "Color transfer between
//     images". IEEE Computer Graphics and Applications, 2001.
//   - A. Bousseau, M. Kaplan, J. Thollot, F. Sillion. "Interactive watercolor
//     rendering with temporal coherence and abstraction". NPAR 2006.
//   - J. F. Blinn. "Simulation of wrinkled surfaces". SIGGRAPH 1978. (relieve)
// =============================================================================
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

// -----------------------------------------------------------------------------
// Parámetros ajustables en tiempo real (trackbars / SeekBars)
// -----------------------------------------------------------------------------
struct ParametrosAcuarela {
    // 1. Reducción de ruido  -> principal carga computacional
    int    bilateralD       = 9;     // diámetro de la ventana del bilateral
    int    pasadasBilateral = 3;     // número de aplicaciones del bilateral
    int    medianaManchas   = 5;     // ventana de la mediana (3 o 5: OpenCL solo implementa
                                     // esas; con 7+ OpenCV vuelve a la CPU y pierde la GPU)
    // 3. Kuwahara
    int    radioKuwahara    = 4;     // r: cada cuadrante mide (2h+1)², h = ⌈r/2⌉ (a media resolución)
    // 5. Pinceladas
    int    largoPincelada   = 3;     // L: muestras a cada lado (2L+1 remap)  -> "saturar"
    double pasoPincelada    = 2.5;   // píxeles entre muestras
    // 6. Kernel propio DoG
    int    kernelDoG        = 7;     // tamaño n x n (impar)  -> "saturar"
    double sigmaDoG         = 1.0;   // sigma de la gaussiana pequeña (la grande = 2*sigma)
    // 7. Densidad de pigmento
    double fBorde           = 4.0;   // oscurecimiento en el borde de las manchas
    double fLapiz           = 0.9;   // dibujo previo a lápiz
    // 8. Relieve
    double fRelieve         = 0.8;   // pendiente de la luz difusa
    double fBrillo          = 2.0;   // brillo especular en las crestas de pintura
    double alturaTrazo      = 0.06;  // aporte de los trazos a la altura
    double alturaLuz        = 0.10;  // aporte de la luminancia (lo claro sobresale)
    // 2. Paletas
    double contrasteL       = 8.0;   // Gray Tree baja L, La Ciotat sube L
    double cromaGris        = 0.9;   // escala del color (a,b) en la paleta gris
    double cromaColor       = 0.64;  // escala del color (a,b) en la paleta de color
};

// Marca opcional para perfilar el tiempo de cada etapa (vacía por defecto)
#ifndef MARCA_ETAPA
#define MARCA_ETAPA(nombre)
#endif

inline int hacerImpar(int v, int minimo = 1) {
    if (v < minimo) v = minimo;
    return (v % 2 == 0) ? v + 1 : v;
}

// -----------------------------------------------------------------------------
// Paleta = media y desviación estándar por canal en el espacio Lab
// -----------------------------------------------------------------------------
struct Paleta {
    cv::Scalar media, desv;
};

inline Paleta paletaDeImagen(const cv::Mat& bgr) {
    cv::Mat lab;
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    Paleta p;
    cv::meanStdDev(lab, p.media, p.desv);
    return p;
}

// -----------------------------------------------------------------------------
// KERNEL PROPIO: Diferencia de Gaussianas (DoG)
//      K = G_s - G_{2s}        (n x n, separable: G = g * g^T)
//  Suma cero: en zonas planas la respuesta es 0; en un borde la respuesta es
//  positiva del lado claro y negativa del lado oscuro (aprox. -Laplaciano de G).
//  - |K * I| sobre las pinceladas   -> borde (acumulación de pigmento)
//  - K * I  < 0 sobre la cámara      -> trazo de lápiz en el lado oscuro
// -----------------------------------------------------------------------------
inline cv::Mat crearKernelDoG(int n, double sigma) {
    n = hacerImpar(n, 3);
    cv::Mat g1 = cv::getGaussianKernel(n, sigma,       CV_32F);
    cv::Mat g2 = cv::getGaussianKernel(n, 2.0 * sigma, CV_32F);
    cv::Mat K = g1 * g1.t() - g2 * g2.t();
    return K;
}

// Ruido gaussiano suavizado y normalizado a [-escala, escala]
inline cv::Mat ruidoSuave(cv::Size tam, double sigma, double escala, cv::RNG& rng) {
    cv::Mat n(tam, CV_32F);
    rng.fill(n, cv::RNG::NORMAL, 0.0, 1.0);
    cv::GaussianBlur(n, n, cv::Size(0, 0), sigma);
    double mn, mx;
    cv::minMaxLoc(n, &mn, &mx);
    n *= escala / std::max(std::abs(mn), std::abs(mx));
    return n;
}

// -----------------------------------------------------------------------------
// FILTRO DE KUWAHARA (4 cuadrantes) -> manchas planas con bordes nítidos
//  Alrededor de cada píxel hay 4 ventanas de (2h+1)x(2h+1) que lo tienen como
//  esquina. Se calcula la media y la varianza de la luminancia de cada una:
//      μ = E[I]        σ² = E[I²] − E[I]²
//  y el píxel toma la media de color de la ventana con MENOR varianza: la que
//  no cruza un borde. Así se alisa dentro de cada zona sin mezclar zonas.
//
//  Implementación: la ventana de la esquina superior izquierda de p está
//  CENTRADA en p − (h, h). Con la imagen rellenada h píxeles por lado, un solo
//  boxFilter centrado da las medias de las 4 ventanas: cada cuadrante es un
//  recorte (ROI, sin copiar memoria) desplazado (0|2h, 0|2h). Son 3 boxFilter
//  (color, I, I²) en vez de 12.
// -----------------------------------------------------------------------------
template <typename M>
struct EtapasKuwahara { M relleno, gris, gris2, media3, mediaG, mediaG2, tmp, var, varMin, mascara; };

template <typename M>
void kuwahara(const M& src3f, int radio, M& dst, EtapasKuwahara<M>& k) {
    using namespace cv;
    const int h = std::max(1, (radio + 1) / 2);
    const Size ventana(2 * h + 1, 2 * h + 1), tam = src3f.size();
    copyMakeBorder(src3f, k.relleno, h, h, h, h, BORDER_REFLECT);
    cvtColor(k.relleno, k.gris, COLOR_BGR2GRAY);
    multiply(k.gris, k.gris, k.gris2);
    boxFilter(k.relleno, k.media3,  -1, ventana, Point(-1, -1), true, BORDER_REFLECT);
    boxFilter(k.gris,    k.mediaG,  -1, ventana, Point(-1, -1), true, BORDER_REFLECT);
    boxFilter(k.gris2,   k.mediaG2, -1, ventana, Point(-1, -1), true, BORDER_REFLECT);
    multiply(k.mediaG, k.mediaG, k.tmp);
    subtract(k.mediaG2, k.tmp, k.var);                         // σ² = E[I²] − E[I]²

    const Point esquina[4] = {Point(0, 0), Point(2 * h, 0), Point(0, 2 * h), Point(2 * h, 2 * h)};
    for (int q = 0; q < 4; q++) {
        const Rect roi(esquina[q], tam);
        M media(k.media3, roi), var(k.var, roi);
        if (q == 0) {
            media.copyTo(dst);
            var.copyTo(k.varMin);
        } else {
            compare(var, k.varMin, k.mascara, CMP_LT);          // 255 donde es menor
            media.copyTo(dst, k.mascara);
            min(var, k.varMin, k.varMin);
        }
    }
}

// -----------------------------------------------------------------------------
// Recursos precalculados. Se regeneran solo si cambian parámetros o tamaño.
// Las texturas se guardan en el tipo M para que, en el pipeline GPU, ya estén
// en la VRAM y no se suban en cada frame.
// -----------------------------------------------------------------------------
template <typename M>
struct RecursosAcuarela {
    Paleta grisBase, colorBase;   // estadísticas originales de los cuadros
    Paleta gris, color;           // con contraste / croma aplicados
    cv::Mat kernelDoG, elementoLapiz;
    cv::Mat gaussMascara = cv::getGaussianKernel(13, 2.0, CV_32F);  // 1D, σ = 2
    cv::Mat gaussTensor  = cv::getGaussianKernel(13, 2.0, CV_32F);  // 1D, σ = 2 (a media res.)
    // Dirección y pinceladas se calculan a MEDIA resolución (4 veces menos píxeles)
    M ruidoTrazo;                 // ruido que la LIC estira en trazos
    M rejilla, unos;              // (x, y) de cada píxel en 2 canales; matriz de 1

    cv::Size tam;
    int n = -1;
    double sigma = -1, contL = -1, cGris = -1, cColor = -1;

    void cargarPaletas(const cv::Mat& cuadroGris, const cv::Mat& cuadroColor) {
        grisBase  = paletaDeImagen(cuadroGris);
        colorBase = paletaDeImagen(cuadroColor);
        contL = -1;  // fuerza recalcular
    }

    void actualizar(const ParametrosAcuarela& p, cv::Size tamFrame) {
        if (p.kernelDoG != n || p.sigmaDoG != sigma) {
            n = p.kernelDoG; sigma = p.sigmaDoG;
            kernelDoG = crearKernelDoG(n, sigma);
        }
        if (elementoLapiz.empty())
            elementoLapiz = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));

        if (p.contrasteL != contL || p.cromaGris != cGris || p.cromaColor != cColor) {
            contL = p.contrasteL; cGris = p.cromaGris; cColor = p.cromaColor;
            gris = grisBase;  color = colorBase;
            gris.media[0]  -= contL;      color.media[0] += contL;
            gris.desv[1]   *= cGris;      gris.desv[2]   *= cGris;
            color.desv[1]  *= cColor;     color.desv[2]  *= cColor;
        }

        if (tamFrame != tam) {
            tam = tamFrame;
            const cv::Size medio(tam.width / 2, tam.height / 2);
            cv::RNG rng(5);  // semilla fija: mismas texturas en CPU y GPU
            cv::Mat trazo = ruidoSuave(medio, 0.8, 1.0, rng);
            cv::Mat xy(medio, CV_32FC2);
            for (int y = 0; y < medio.height; y++)
                for (int x = 0; x < medio.width; x++)
                    xy.at<cv::Vec2f>(y, x) = cv::Vec2f(float(x), float(y));
            trazo.copyTo(ruidoTrazo);
            xy.copyTo(rejilla);
            cv::Mat(medio, CV_32F, cv::Scalar(1.0)).copyTo(unos);
        }
    }
};

// -----------------------------------------------------------------------------
// Etapas intermedias (reutilizadas entre frames: evita reservar memoria)
// -----------------------------------------------------------------------------
template <typename M>
struct EtapasAcuarela {
    // máscara
    M grisBA, grisBAEsc, silueta, siluetaSuave, alfa1, alfa3;
    // reducción de ruido
    M pequena, bilA, bilB, medPeq, manchas;
    // paletas
    M lab8, labF, labG, labC, diff, labMezcla, color, colorF;
    // Kuwahara
    M colorPeq, kuwaPeq, kuwa;
    EtapasKuwahara<M> k;
    // dirección del pincel (tensor de estructura)
    M grisPeq, grisPeqF, ix, iy, jxx, jyy, jxy, jdif, jxy2, angulo, tx, ty, t2c;
    // pinceladas (LIC): color (3 canales) + ruido (1 canal) viajan juntos
    M capas, mapa, muestra, suma, pincelPeq, trazosPeq, pincel, trazos;
    // bordes y lápiz
    M grisPincel, respBorde, bordeAbs, bordeTrunc, borde;
    M grisCam, grisCamS, grisCamEq, respLapiz, lapizEsc, lapizPos, lapizTrunc, lapiz;
    // densidad de pigmento
    M densidad, densidad3, unoMenosC, t1, t2, pigmento;
    // relieve
    M altura, hx, hy, luz, brillo, luz3, brillo3, salida;
    M final;
};

// -----------------------------------------------------------------------------
// PIPELINE (idéntico para CPU y GPU)
//   camara   : frame BGR de la cámara
//   badApple : frame BGR del video Bad Apple (cualquier tamaño)
// -----------------------------------------------------------------------------
template <typename M>
void aplicarAcuarela(const M& camara, const M& badApple, const RecursosAcuarela<M>& r,
                     const ParametrosAcuarela& p, EtapasAcuarela<M>& e) {
    using namespace cv;
    const Size tam = camara.size();

    // ---- 0. Máscara Bad Apple: 1 = silueta negra, 0 = fondo blanco ----------
    cvtColor(badApple, e.grisBA, COLOR_BGR2GRAY);
    resize(e.grisBA, e.grisBAEsc, tam, 0, 0, INTER_LINEAR);
    threshold(e.grisBAEsc, e.silueta, 127, 255, THRESH_BINARY_INV);
    // Transición suave: gaussiana σ=2 de 13x13 aplicada como dos pasadas 1D
    // (G2D = g·gᵀ, 13+13 multiplicaciones por píxel en vez de 169).
    // GaussianBlur(Size(0,0), 2.0) da lo mismo, pero en OpenCL (GPU Mali) no
    // tiene kernel para ese caso y se ejecuta en la CPU, frenando el pipeline.
    sepFilter2D(e.silueta, e.siluetaSuave, -1, r.gaussMascara, r.gaussMascara);
    e.siluetaSuave.convertTo(e.alfa1, CV_32F, 1.0 / 255.0);
    cvtColor(e.alfa1, e.alfa3, COLOR_GRAY2BGR);

    MARCA_ETAPA("mascara");

    // ---- 1. Reducción de ruido (a media resolución) -------------------------
    resize(camara, e.pequena, Size(), 0.5, 0.5, INTER_AREA);
    e.pequena.copyTo(e.bilA);
    for (int i = 0; i < std::max(1, p.pasadasBilateral); i++) {
        bilateralFilter(e.bilA, e.bilB, std::max(1, p.bilateralD), 60.0, 9.0);
        std::swap(e.bilA, e.bilB);
    }
    medianBlur(e.bilA, e.medPeq, hacerImpar(p.medianaManchas, 3));
    resize(e.medPeq, e.manchas, tam, 0, 0, INTER_LINEAR);

    MARCA_ETAPA("abstraccion");

    // ---- 2. Paletas: transferencia de color de Reinhard en Lab --------------
    //   x' = (x - media_cam) / desv_cam * desv_cuadro + media_cuadro
    //      = x * escala + desplazamiento                     (por canal)
    cvtColor(e.manchas, e.lab8, COLOR_BGR2Lab);
    Scalar mo, so;
    meanStdDev(e.lab8, mo, so);
    Scalar escG, despG, escC, despC;
    for (int c = 0; c < 3; c++) {
        escG[c]  = r.gris.desv[c]  / (so[c] + 1e-6);
        despG[c] = r.gris.media[c]  - mo[c] * escG[c];
        escC[c]  = r.color.desv[c] / (so[c] + 1e-6);
        despC[c] = r.color.media[c] - mo[c] * escC[c];
    }
    e.lab8.convertTo(e.labF, CV_32F);
    multiply(e.labF, escG, e.labG);  add(e.labG, despG, e.labG);
    multiply(e.labF, escC, e.labC);  add(e.labC, despC, e.labC);
    // mezcla = color + (gris - color) * alfa
    subtract(e.labG, e.labC, e.diff);
    multiply(e.diff, e.alfa3, e.diff);
    add(e.labC, e.diff, e.labMezcla);
    e.labMezcla.convertTo(e.lab8, CV_8U);                            // satura a [0,255]
    cvtColor(e.lab8, e.color, COLOR_Lab2BGR);
    e.color.convertTo(e.colorF, CV_32F, 1.0 / 255.0);

    MARCA_ETAPA("paletas");

    // ---- 3. Manchas de óleo: Kuwahara a media resolución --------------------
    resize(e.colorF, e.colorPeq, Size(), 0.5, 0.5, INTER_AREA);
    kuwahara(e.colorPeq, p.radioKuwahara, e.kuwaPeq, e.k);

    MARCA_ETAPA("kuwahara");

    // ---- 4. Dirección del pincel: tensor de estructura (media resolución) ---
    //   Ix, Iy = Sobel(I)        J = G_σ * [Ix²  IxIy; IxIy  Iy²]
    //   El gradiente apunta a través del borde; el pincel va A LO LARGO:
    //   θ = ½·atan2(2·Jxy, Jxx − Jyy) + π/2,   t = (cos θ, sin θ)
    //   Suavizar J (no el ángulo) evita que direcciones opuestas se anulen.
    cvtColor(e.pequena, e.grisPeq, COLOR_BGR2GRAY);
    e.grisPeq.convertTo(e.grisPeqF, CV_32F, 1.0 / 255.0);
    Sobel(e.grisPeqF, e.ix, CV_32F, 1, 0, 3);
    Sobel(e.grisPeqF, e.iy, CV_32F, 0, 1, 3);
    multiply(e.ix, e.ix, e.t1);  sepFilter2D(e.t1, e.jxx, -1, r.gaussTensor, r.gaussTensor);
    multiply(e.iy, e.iy, e.t1);  sepFilter2D(e.t1, e.jyy, -1, r.gaussTensor, r.gaussTensor);
    multiply(e.ix, e.iy, e.t1);  sepFilter2D(e.t1, e.jxy, -1, r.gaussTensor, r.gaussTensor);
    subtract(e.jxx, e.jyy, e.jdif);
    multiply(e.jxy, Scalar::all(2.0), e.jxy2);
    phase(e.jdif, e.jxy2, e.angulo);                                 // atan2(2Jxy, Jxx−Jyy)
    e.angulo.convertTo(e.angulo, CV_32F, 0.5, CV_PI / 2);            // ½·φ + π/2
    polarToCart(r.unos, e.angulo, e.tx, e.ty);                       // vector unitario
    merge(std::vector<M>{e.tx, e.ty}, e.t2c);                        // (tx, ty) en 2 canales

    MARCA_ETAPA("direccion");

    // ---- 5. Pinceladas: convolución a lo largo del flujo (LIC) --------------
    //   pincel(p) = 1/(2L+1) · Σ_{s=-L..L} kuwahara(p + s·h·t(p))
    //   trazos(p) = 1/√(2L+1) · Σ ruido(p + s·h·t(p))    -> ruido estirado = trazo
    //   remap toma cada píxel de la posición mapa = (x, y) + s·h·t con
    //   interpolación. Color y ruido van en una imagen de 4 canales: un solo
    //   remap por muestra. Se hace a media resolución (h en píxeles de ella).
    const int L = std::max(0, p.largoPincelada);
    merge(std::vector<M>{e.kuwaPeq, r.ruidoTrazo}, e.capas);         // B, G, R, ruido
    e.capas.copyTo(e.suma);
    for (int s = -L; s <= L; s++) {
        if (s == 0) continue;
        scaleAdd(e.t2c, s * p.pasoPincelada * 0.5, r.rejilla, e.mapa); // (x, y) + d·t
        remap(e.capas, e.muestra, e.mapa, noArray(), INTER_LINEAR, BORDER_REFLECT);
        add(e.suma, e.muestra, e.suma);
    }
    cvtColor(e.suma, e.pincelPeq, COLOR_BGRA2BGR);                    // canales 0..2
    extractChannel(e.suma, e.trazosPeq, 3);                          // canal 3
    resize(e.pincelPeq, e.pincel, tam, 0, 0, INTER_LINEAR);
    resize(e.trazosPeq, e.trazos, tam, 0, 0, INTER_LINEAR);
    e.pincel.convertTo(e.pincel, CV_32F, 1.0 / (2 * L + 1));
    e.trazos.convertTo(e.trazos, CV_32F, 1.0 / std::sqrt(2.0 * L + 1));
    resize(e.kuwaPeq, e.kuwa, tam, 0, 0, INTER_LINEAR);              // solo para mostrarla

    MARCA_ETAPA("pinceladas");

    // ---- 6. Borde de cada mancha (KERNEL PROPIO) ----------------------------
    cvtColor(e.pincel, e.grisPincel, COLOR_BGR2GRAY);
    filter2D(e.grisPincel, e.respBorde, CV_32F, r.kernelDoG);
    absdiff(e.respBorde, Scalar::all(0), e.bordeAbs);                // |K * I|
    e.bordeAbs.convertTo(e.bordeAbs, CV_32F, 6.0);
    threshold(e.bordeAbs, e.bordeTrunc, 1.0, 1.0, THRESH_TRUNC);     // min(x, 1)
    GaussianBlur(e.bordeTrunc, e.borde, Size(3, 3), 0);

    MARCA_ETAPA("borde");

    // ---- 6b. Dibujo previo a lápiz (mismo KERNEL PROPIO) --------------------
    cvtColor(camara, e.grisCam, COLOR_BGR2GRAY);
    GaussianBlur(e.grisCam, e.grisCamS, Size(3, 3), 0);
    equalizeHist(e.grisCamS, e.grisCamEq);
    filter2D(e.grisCamEq, e.respLapiz, CV_32F, r.kernelDoG);
    e.respLapiz.convertTo(e.lapizEsc, CV_32F, -1.0 / 40.0);          // lado oscuro > 0
    threshold(e.lapizEsc, e.lapizPos, 0.0, 0.0, THRESH_TOZERO);      // max(x, 0)
    threshold(e.lapizPos, e.lapizTrunc, 1.0, 1.0, THRESH_TRUNC);     // min(x, 1)
    morphologyEx(e.lapizTrunc, e.lapiz, MORPH_OPEN, r.elementoLapiz); // quita puntos sueltos

    MARCA_ETAPA("lapiz");

    // ---- 7. Densidad de pigmento (Bousseau 2006) ----------------------------
    //   d - 1 = fBorde·borde + fLapiz·lapiz
    //   C' = C - C(1 - C)(d - 1)      (oscurece sin saturar: C' ∈ [0, 1])
    addWeighted(e.borde, p.fBorde, e.lapiz, p.fLapiz, 0.0, e.densidad);
    cvtColor(e.densidad, e.densidad3, COLOR_GRAY2BGR);
    subtract(Scalar::all(1.0), e.pincel, e.unoMenosC);
    multiply(e.pincel, e.unoMenosC, e.t1);
    multiply(e.t1, e.densidad3, e.t2);
    subtract(e.pincel, e.t2, e.pigmento);

    MARCA_ETAPA("densidad");

    // ---- 8. Relieve de la pintura (impasto) ---------------------------------
    //   h = a·trazos + b·luminancia            (altura de la capa de pintura)
    //   n ∝ (−∂h/∂x, −∂h/∂y, 1)                (Sobel = derivada)
    //   luz desde arriba a la izquierda, l ∝ (−1, −1):
    //   difusa  = 1 + k·(n·l) = 1 − k·(∂h/∂x + ∂h/∂y)
    //   brillo  = s·max(difusa − 1, 0)²        (solo en las crestas iluminadas)
    //   salida  = pigmento · difusa + brillo
    addWeighted(e.trazos, p.alturaTrazo, e.grisPincel, p.alturaLuz, 0.0, e.altura);
    Sobel(e.altura, e.hx, CV_32F, 1, 0, 3);
    Sobel(e.altura, e.hy, CV_32F, 0, 1, 3);
    addWeighted(e.hx, -p.fRelieve, e.hy, -p.fRelieve, 1.0, e.luz);
    subtract(e.luz, Scalar::all(1.0), e.brillo);
    threshold(e.brillo, e.brillo, 0.0, 0.0, THRESH_TOZERO);          // max(x, 0)
    multiply(e.brillo, e.brillo, e.brillo, p.fBrillo);
    cvtColor(e.luz, e.luz3, COLOR_GRAY2BGR);
    cvtColor(e.brillo, e.brillo3, COLOR_GRAY2BGR);
    multiply(e.pigmento, e.luz3, e.salida);
    add(e.salida, e.brillo3, e.salida);
    e.salida.convertTo(e.final, CV_8U, 255.0);

    MARCA_ETAPA("relieve");
}
