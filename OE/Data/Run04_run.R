# Run EvoDom program and add some results to file,

source("h5_funcs.R")

reps <- 200

for (rep in 1:reps) {

  system("../build/EvoLearn_Native Run04_inp.toml")

  d1 <- h5_dt("Run04_pop.h5")
  av_alive <- with(d1, mean(alive))
  av_w0 <- with(d1, mean(w0))
  sd_w0 <- with(d1, sd(w0))
  av_alph_w <- with(d1, mean(alph_w))
  sd_alph_w <- with(d1, sd(alph_w))
  av_ah_prop <- with(d1, mean(ah_prop))
  sd_ah_prop <- with(d1, sd(ah_prop))
  av_h_thr <- with(d1, mean(h_thr))
  sd_h_thr <- with(d1, sd(h_thr))
  av_e_thr <- with(d1, mean(e_thr))
  sd_e_thr <- with(d1, sd(e_thr))
  dr <- data.frame(av_alive = av_alive,
                   av_w0 = av_w0,
                   av_alph_w = av_alph_w,
                   av_ah_prop = av_ah_prop,
                   av_h_thr = av_h_thr,
                   av_e_thr = av_e_thr,
                   sd_w0 = sd_w0,
                   sd_alph_w = sd_alph_w,
                   sd_ah_prop = sd_ah_prop,
                   sd_h_thr = sd_h_thr,
                   sd_e_thr = sd_e_thr)

  dr1 <- read.delim("Run04_data.csv", sep = ",")
  dr1 <- rbind(dr1, dr)
  write.table(dr1, "Run04_data.csv", quote = FALSE,
              sep = ",", row.names = FALSE)
}
