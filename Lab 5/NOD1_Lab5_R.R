# ==============================================================================
# Laboratorium 5 - Zadanie 2: Implementacja modelowania regresji w jezyku R
# Zbior danych: diabetes (wspolny podzial trening/test z zadaniem 1 w Pythonie)
# ==============================================================================

# Dolaczenie biblioteki uzytkownika (jesli uruchamiane z Rscript)
user_lib <- Sys.getenv("R_LIBS_USER")
if (nzchar(user_lib) && dir.exists(user_lib)) {
  .libPaths(c(user_lib, .libPaths()))
}

suppressPackageStartupMessages({
  library(glmnet)
  library(lmtest)
  library(nnet)
  library(neuralnet)
})

set.seed(42)

# Katalogi wyjsciowe
dir.create("wykresy_r", showWarnings = FALSE)
dir.create("wyniki_r", showWarnings = FALSE)

# Funkcja pomocnicza do metryk regresji
oblicz_metryki <- function(y_true, y_pred) {
  res <- y_true - y_pred
  mse <- mean(res^2)
  rmse <- sqrt(mse)
  mae <- mean(abs(res))
  ss_res <- sum(res^2)
  ss_tot <- sum((y_true - mean(y_true))^2)
  r2 <- 1 - ss_res / ss_tot
  c(R2 = r2, MSE = mse, RMSE = rmse, MAE = mae)
}

# Funkcja pomocnicza dla statystyki Durbin-Watsona na dowolnym wektorze reszt
dw_stat <- function(res) {
  sum(diff(res)^2) / sum(res^2)
}

# ==============================================================================
# 1. WCZYTANIE DANYCH (ten sam zbior i podzial train/test co w Pythonie)
# ==============================================================================
train <- read.csv("dane/diabetes_train.csv")
test  <- read.csv("dane/diabetes_test.csv")

cat("=== 1. CHARAKTERYSTYKA ZBIORU DANYCH ===\n")
cat(sprintf("Treningowy: %d wierszy, %d kolumn\n", nrow(train), ncol(train)))
cat(sprintf("Testowy:    %d wierszy, %d kolumn\n", nrow(test), ncol(test)))
print(str(train))

feature_names <- setdiff(names(train), "target")
X_tr_raw <- as.matrix(train[, feature_names])
y_tr     <- train$target
X_te_raw <- as.matrix(test[, feature_names])
y_te     <- test$target

# Przygotowanie 3 skal danych (parametry wylacznie ze zbioru treningowego!)
# (a) Standaryzacja (scale: srednia 0, odch. std 1)
tr_means <- apply(X_tr_raw, 2, mean)
tr_sds   <- apply(X_tr_raw, 2, sd)
X_tr_std <- scale(X_tr_raw, center = tr_means, scale = tr_sds)
X_te_std <- scale(X_te_raw, center = tr_means, scale = tr_sds)

# (b) Normalizacja Min-Max [0, 1]
tr_mins <- apply(X_tr_raw, 2, min)
tr_maxs <- apply(X_tr_raw, 2, max)
X_tr_mm <- scale(X_tr_raw, center = tr_mins, scale = (tr_maxs - tr_mins))
X_te_mm <- scale(X_te_raw, center = tr_mins, scale = (tr_maxs - tr_mins))

train_std <- as.data.frame(X_tr_std); train_std$target <- y_tr
test_std  <- as.data.frame(X_te_std); test_std$target  <- y_te

train_mm <- as.data.frame(X_tr_mm); train_mm$target <- y_tr
test_mm  <- as.data.frame(X_te_mm); test_mm$target  <- y_te

# ==============================================================================
# 2. REGRESJA LINIOWA (lm), RIDGE I LASSO (glmnet) ORAZ SIECI NEURONOWE
# ==============================================================================
cat("\n=== 2. MODEL REGRESJI LINIOWEJ lm() ===\n")
model_lm <- lm(target ~ ., data = train_std)
s_lm <- summary(model_lm)
print(s_lm)

# Zapis tabeli wspolczynnikow lm()
lm_coef_df <- as.data.frame(s_lm$coefficients)
lm_coef_df <- cbind(Zmienna = rownames(lm_coef_df), lm_coef_df)
colnames(lm_coef_df) <- c("Zmienna", "Estymator", "Blad_std", "Statystyka_t", "p_value")
write.csv(lm_coef_df, "wyniki_r/lm_summary.csv", row.names = FALSE)

pred_lm_tr <- predict(model_lm, newdata = train_std)
pred_lm_te <- predict(model_lm, newdata = test_std)

cat("\n=== 3. REGRESJA RIDGE I LASSO (glmnet) ===\n")
# Uwaga: w glmnet alpha = 0 oznacza Ridge, alpha = 1 oznacza Lasso
# Jawna siatka lambda gwarantuje, ze wartosci s = 1.0 i s = 10.0 leza wewnatrz siatki
lambda_grid <- 10^seq(3, -2, length.out = 120)
set.seed(42)
cv_ridge <- cv.glmnet(X_tr_std, y_tr, alpha = 0, lambda = lambda_grid, nfolds = 5, standardize = FALSE)
cv_lasso <- cv.glmnet(X_tr_std, y_tr, alpha = 1, lambda = lambda_grid, nfolds = 5, standardize = FALSE)

cat(sprintf("Optymalne lambda (5-fold CV): Ridge lambda.min = %.4f, Lasso lambda.min = %.4f\n",
            cv_ridge$lambda.min, cv_lasso$lambda.min))

# Modele dla lambda = 1.0 oraz dla optymalnego lambda.min
ridge_fit <- glmnet(X_tr_std, y_tr, alpha = 0, lambda = lambda_grid, standardize = FALSE)
lasso_fit <- glmnet(X_tr_std, y_tr, alpha = 1, lambda = lambda_grid, standardize = FALSE)

pred_ridge1_tr  <- as.vector(predict(ridge_fit, newx = X_tr_std, s = 1.0))
pred_ridge1_te  <- as.vector(predict(ridge_fit, newx = X_te_std, s = 1.0))
pred_ridgecv_tr <- as.vector(predict(cv_ridge,  newx = X_tr_std, s = "lambda.min"))
pred_ridgecv_te <- as.vector(predict(cv_ridge,  newx = X_te_std, s = "lambda.min"))

pred_lasso1_tr  <- as.vector(predict(lasso_fit, newx = X_tr_std, s = 1.0))
pred_lasso1_te  <- as.vector(predict(lasso_fit, newx = X_te_std, s = 1.0))
pred_lassocv_tr <- as.vector(predict(cv_lasso,  newx = X_tr_std, s = "lambda.min"))
pred_lassocv_te <- as.vector(predict(cv_lasso,  newx = X_te_std, s = "lambda.min"))

# Wykres sciezek regularyzacji i CV w glmnet
png("wykresy_r/01_r_glmnet_sciezki.png", width = 1400, height = 600, res = 130)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3.5, 1.5))
plot(ridge_fit, xvar = "lambda", label = TRUE, main = "Sciezka regularyzacji Ridge (glmnet)")
abline(v = log(cv_ridge$lambda.min), lty = 2, col = "red")
plot(lasso_fit, xvar = "lambda", label = TRUE, main = "Sciezka regularyzacji Lasso (glmnet)")
abline(v = log(cv_lasso$lambda.min), lty = 2, col = "red")
dev.off()

cat("\n=== 4. SIECI NEURONOWE W R (nnet oraz neuralnet) ===\n")
# (a) nnet (1 warstwa ukryta, regularyzacja wag decay, aktywacja liniowa na wyjsciu)
y_mean <- mean(y_tr); y_sd <- sd(y_tr)
y_tr_std <- (y_tr - y_mean) / y_sd

set.seed(42)
nn_nnet <- nnet(X_tr_std, y_tr_std, size = 8, linout = TRUE, decay = 0.3, maxit = 1000, trace = FALSE)
pred_nnet_tr <- as.vector(predict(nn_nnet, X_tr_std)) * y_sd + y_mean
pred_nnet_te <- as.vector(predict(nn_nnet, X_te_std)) * y_sd + y_mean

# (b) neuralnet (2 warstwy ukryte: 8 i 4 neurony, na danych znormalizowanych [0,1])
y_min <- min(y_tr); y_max <- max(y_tr)
train_nn2 <- as.data.frame(X_tr_mm)
train_nn2$target <- (y_tr - y_min) / (y_max - y_min)
f_nn <- as.formula(paste("target ~", paste(feature_names, collapse = " + ")))
set.seed(42)
nn_deep <- neuralnet(f_nn, data = train_nn2, hidden = c(8, 4), linear.output = TRUE,
                     stepmax = 1e6, threshold = 0.05)
pred_deep_tr <- as.vector(compute(nn_deep, as.data.frame(X_tr_mm))$net.result) * (y_max - y_min) + y_min
pred_deep_te <- as.vector(compute(nn_deep, as.data.frame(X_te_mm))$net.result) * (y_max - y_min) + y_min

# Zbiorcza tabela wynikow wszystkich modeli w R
modele_lista <- list(
  list(tr = pred_lm_tr,      te = pred_lm_te),
  list(tr = pred_ridge1_tr,  te = pred_ridge1_te),
  list(tr = pred_ridgecv_tr, te = pred_ridgecv_te),
  list(tr = pred_lasso1_tr,  te = pred_lasso1_te),
  list(tr = pred_lassocv_tr, te = pred_lassocv_te),
  list(tr = pred_nnet_tr,    te = pred_nnet_te),
  list(tr = pred_deep_tr,    te = pred_deep_te)
)
names(modele_lista) <- c(
  "Regresja liniowa (lm)",
  "Ridge (glmnet, lambda=1.0)",
  sprintf("Ridge CV (lambda=%.2f)", cv_ridge$lambda.min),
  "Lasso (glmnet, lambda=1.0)",
  sprintf("Lasso CV (lambda=%.2f)", cv_lasso$lambda.min),
  "Siec neuronowa (nnet, 8)",
  "Siec neuronowa (neuralnet, 8-4)"
)

wyniki_r <- do.call(rbind, lapply(names(modele_lista), function(nm) {
  m_tr <- oblicz_metryki(y_tr, modele_lista[[nm]]$tr)
  m_te <- oblicz_metryki(y_te, modele_lista[[nm]]$te)
  data.frame(
    Model = nm,
    R2_train = round(m_tr["R2"], 4),
    R2_test  = round(m_te["R2"], 4),
    MSE_test = round(m_te["MSE"], 4),
    RMSE_test = round(m_te["RMSE"], 4),
    MAE_test = round(m_te["MAE"], 4),
    row.names = NULL
  )
}))
print(wyniki_r)
write.csv(wyniki_r, "wyniki_r/porownanie_modeli_r.csv", row.names = FALSE)

# Wykres dopasowania modeli (Predykcja vs Rzeczywistosc)
png("wykresy_r/02_r_dopasowanie_modeli.png", width = 1600, height = 500, res = 130)
par(mfrow = c(1, 4), mar = c(4.5, 4.5, 3.5, 1.2))
wyb_r <- c("Regresja liniowa (lm)", "Ridge (glmnet, lambda=1.0)",
           "Lasso (glmnet, lambda=1.0)", "Siec neuronowa (nnet, 8)")
for (nm in wyb_r) {
  yp <- modele_lista[[nm]]$te
  m <- oblicz_metryki(y_te, yp)
  plot(y_te, yp, pch = 19, col = rgb(0.15, 0.45, 0.72, 0.7),
       xlim = c(20, 350), ylim = c(20, 350),
       xlab = "Wartosc rzeczywista (target)", ylab = "Predykcja",
       main = sprintf("%s\nR2=%.3f, RMSE=%.1f", nm, m["R2"], m["RMSE"]))
  abline(0, 1, col = "red", lty = 2, lwd = 2)
  grid()
}
dev.off()

# ==============================================================================
# 3. ANALIZA WAZNOSCI CECH W RIDGE (R.pdf slajd 8)
# ==============================================================================
cat("\n=== 5. WAZNOSC CECH W RIDGE ===\n")
coef_ridge_std <- as.vector(coef(ridge_fit, s = 1.0))[-1]  # pomijamy intercept
imp_std <- abs(coef_ridge_std)
names(imp_std) <- feature_names

# Dla porownania: Ridge bez standaryzacji (dane oryginalne)
ridge_raw_nostd <- glmnet(X_tr_raw, y_tr, alpha = 0, lambda = lambda_grid, standardize = FALSE)
coef_ridge_raw  <- as.vector(coef(ridge_raw_nostd, s = 1.0))[-1]
imp_raw <- abs(coef_ridge_raw)
names(imp_raw) <- feature_names

coef_lasso_std <- as.vector(coef(lasso_fit, s = 1.0))[-1]

df_imp_r <- data.frame(
  Cecha = feature_names,
  Beta_Ridge_std = round(coef_ridge_std, 4),
  Abs_Beta_Ridge_std = round(imp_std, 4),
  Abs_Beta_Ridge_oryg = round(imp_raw, 4),
  Beta_Lasso_std = round(coef_lasso_std, 4)
)
df_imp_r <- df_imp_r[order(-df_imp_r$Abs_Beta_Ridge_std), ]
print(df_imp_r, row.names = FALSE)
write.csv(df_imp_r, "wyniki_r/waznosc_cech_r.csv", row.names = FALSE)

png("wykresy_r/03_r_waznosc_cech_ridge.png", width = 1400, height = 550, res = 130)
par(mfrow = c(1, 2), mar = c(5, 4.5, 3.5, 1.5))
ord1 <- order(imp_std, decreasing = TRUE)
cols1 <- ifelse(coef_ridge_std[ord1] >= 0, "seagreen3", "indianred2")
barplot(imp_std[ord1], las = 2, col = cols1,
        ylab = "|Wspolczynnik beta|",
        main = "Waznosc cech w Ridge (dane zestandaryzowane)\nzielony = (+), czerwony = (-)")
grid(nx = NA, ny = NULL)

ord2 <- order(imp_raw, decreasing = TRUE)
barplot(imp_raw[ord2], las = 2, col = "slategray3",
        ylab = "|Wspolczynnik beta| (jednostki oryginalne)",
        main = "Waznosc pozorna (bez standaryzacji)\nznieksztalcona przez skale cech")
grid(nx = NA, ny = NULL)
dev.off()

# ==============================================================================
# 4. ANALIZA RESZT DLA MODELU REGRESJI LINIOWEJ lm() (R.pdf slajd 7)
# ==============================================================================
cat("\n=== 6. ANALIZA RESZT (lm) ===\n")
res_tr <- residuals(model_lm)
res_te <- y_te - pred_lm_te

sw_tr <- shapiro.test(res_tr)
sw_te <- shapiro.test(res_te)
dw_tr <- dwtest(model_lm)
dw_te_val <- dw_stat(res_te)

print(sw_tr)
print(dw_tr)

df_res_r <- data.frame(
  Zbior = c("Treningowy (lm)", "Testowy (lm)"),
  n = c(length(res_tr), length(res_te)),
  Srednia_reszt = round(c(mean(res_tr), mean(res_te)), 4),
  Odch_std = round(c(sd(res_tr), sd(res_te)), 4),
  Shapiro_W = round(c(sw_tr$statistic, sw_te$statistic), 4),
  Shapiro_p = round(c(sw_tr$p.value, sw_te$p.value), 4),
  Durbin_Watson = round(c(dw_tr$statistic, dw_te_val), 4),
  DW_p = c(round(dw_tr$p.value, 4), NA),
  Normalnosc = ifelse(c(sw_tr$p.value, sw_te$p.value) > 0.05, "TAK", "NIE")
)
print(df_res_r, row.names = FALSE)
write.csv(df_res_r, "wyniki_r/analiza_reszt_r.csv", row.names = FALSE)

png("wykresy_r/04_r_analiza_reszt.png", width = 1600, height = 520, res = 130)
par(mfrow = c(1, 3), mar = c(4.5, 4.5, 3.5, 1.5))
hist(res_tr, breaks = 20, freq = FALSE, col = "lightblue", border = "navy",
     main = sprintf("Histogram reszt (lm, train)\nShapiro-Wilk p = %.4f", sw_tr$p.value),
     xlab = "Reszta (y - y_hat)", ylab = "Gestosc")
curve(dnorm(x, mean = mean(res_tr), sd = sd(res_tr)), add = TRUE, col = "red", lwd = 2, lty = 2)

qqnorm(res_tr, pch = 19, col = rgb(0.1, 0.3, 0.6, 0.7), main = "Wykres Q-Q reszt (lm)")
qqline(res_tr, col = "red", lwd = 2)
grid()

plot(fitted(model_lm), res_tr, pch = 19, col = rgb(0.1, 0.5, 0.5, 0.7),
     xlab = "Wartosc przewidywana (fitted)", ylab = "Reszta",
     main = sprintf("Reszty vs Predykcja\nDurbin-Watson = %.4f (p = %.4f)",
                    dw_tr$statistic, dw_tr$p.value))
abline(h = 0, col = "red", lty = 2, lwd = 2)
grid()
dev.off()

# ==============================================================================
# 5. POROWNANIE JAKOSCI MODELI DLA ROZNYCH SKAL DANYCH W R
# ==============================================================================
cat("\n=== 7. POROWNANIE ROZNYCH SKAL DANYCH W R ===\n")
skale <- list(
  "Oryginalne (bez skalowania)" = list(Xtr = X_tr_raw, Xte = X_te_raw, dtr = train, dte = test, scale_y = FALSE),
  "Standaryzacja (scale)"       = list(Xtr = X_tr_std, Xte = X_te_std, dtr = train_std, dte = test_std, scale_y = TRUE),
  "Normalizacja (Min-Max)"      = list(Xtr = X_tr_mm,  Xte = X_te_mm,  dtr = train_mm,  dte = test_mm,  scale_y = TRUE)
)

wyniki_skale_r <- list()
idx <- 1
for (sk_nm in names(skale)) {
  sk <- skale[[sk_nm]]

  # 1) Regresja liniowa lm()
  m1 <- lm(target ~ ., data = sk$dtr)
  p1 <- predict(m1, newdata = sk$dte)
  wyniki_skale_r[[idx]] <- c(Skala = sk_nm, Model = "Regresja liniowa (lm)", as.list(round(oblicz_metryki(y_te, p1), 4))); idx <- idx + 1

  # 2) Ridge (glmnet, standardize = FALSE zeby zbadac rzeczywisty wplyw skali!)
  m2 <- glmnet(sk$Xtr, y_tr, alpha = 0, lambda = lambda_grid, standardize = FALSE)
  p2 <- as.vector(predict(m2, newx = sk$Xte, s = 1.0))
  wyniki_skale_r[[idx]] <- c(Skala = sk_nm, Model = "Ridge (lambda=1.0)", as.list(round(oblicz_metryki(y_te, p2), 4))); idx <- idx + 1

  p2b <- as.vector(predict(m2, newx = sk$Xte, s = 10.0))
  wyniki_skale_r[[idx]] <- c(Skala = sk_nm, Model = "Ridge (lambda=10.0)", as.list(round(oblicz_metryki(y_te, p2b), 4))); idx <- idx + 1

  # 3) Lasso (glmnet, standardize = FALSE)
  m3 <- glmnet(sk$Xtr, y_tr, alpha = 1, lambda = lambda_grid, standardize = FALSE)
  p3 <- as.vector(predict(m3, newx = sk$Xte, s = 1.0))
  wyniki_skale_r[[idx]] <- c(Skala = sk_nm, Model = "Lasso (lambda=1.0)", as.list(round(oblicz_metryki(y_te, p3), 4))); idx <- idx + 1

  # 4) Siec neuronowa (nnet)
  set.seed(42)
  if (sk$scale_y) {
    m4 <- nnet(sk$Xtr, y_tr_std, size = 8, linout = TRUE, decay = 0.3, maxit = 1000, trace = FALSE)
    p4 <- as.vector(predict(m4, sk$Xte)) * y_sd + y_mean
  } else {
    m4 <- nnet(sk$Xtr, y_tr, size = 8, linout = TRUE, decay = 0.3, maxit = 1000, trace = FALSE)
    p4 <- as.vector(predict(m4, sk$Xte))
  }
  wyniki_skale_r[[idx]] <- c(Skala = sk_nm, Model = "Siec neuronowa (nnet)", as.list(round(oblicz_metryki(y_te, p4), 4))); idx <- idx + 1
}

df_skale_r <- do.call(rbind, lapply(wyniki_skale_r, as.data.frame))
print(df_skale_r, row.names = FALSE)
write.csv(df_skale_r, "wyniki_r/porownanie_skal_r.csv", row.names = FALSE)

# Wykres porownania skal w R
png("wykresy_r/05_r_porownanie_skal.png", width = 1600, height = 720, res = 130)
par(mfrow = c(1, 2), mar = c(11.5, 4.5, 3.8, 1.5))

mat_r2 <- xtabs(R2 ~ Skala + Model, data = df_skale_r)
mat_r2 <- mat_r2[names(skale), unique(df_skale_r$Model)]
barplot(mat_r2, beside = TRUE, las = 2, col = c("#e76f51", "#2a9d8f", "#264653"),
        ylim = c(0, 0.68), cex.names = 0.85,
        ylab = "R2 (zbior testowy)", main = "Porownanie R2 dla roznych skal (R)",
        legend.text = rownames(mat_r2), args.legend = list(x = "topleft", cex = 0.8, bg = "white"))
abline(h = 0, col = "black")
grid(nx = NA, ny = NULL)

mat_rmse <- xtabs(RMSE ~ Skala + Model, data = df_skale_r)
mat_rmse <- mat_rmse[names(skale), unique(df_skale_r$Model)]
barplot(mat_rmse, beside = TRUE, las = 2, col = c("#e76f51", "#2a9d8f", "#264653"),
        ylim = c(0, 82), cex.names = 0.85,
        ylab = "RMSE (mniej = lepiej)", main = "Porownanie RMSE dla roznych skal (R)",
        legend.text = rownames(mat_rmse), args.legend = list(x = "topleft", cex = 0.8, bg = "white"))
grid(nx = NA, ny = NULL)
dev.off()

cat("\n=== ZAKONCZONO POMYSLNIE ===\n")
