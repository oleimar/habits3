# Run EvoDom program and add some results to file,

source("h5_funcs.R")

reps <- 1000

for (rep in 1:reps) {

  system("../build/EvoLearn Run04_inp.toml")

  d1 <- h5_dt("Run04_pop.h5")
  av_alive <- with(d1, mean(alive))
  av_alph_h <- with(d1, mean(alph_h))
  sd_alph_h <- with(d1, sd(alph_h))
  av_h_thr <- with(d1, mean(h_thr))
  sd_h_thr <- with(d1, sd(h_thr))
  av_e_thr <- with(d1, mean(e_thr))
  sd_e_thr <- with(d1, sd(e_thr))
  dr <- data.frame(av_alive = av_alive,
                   av_alph_h = av_alph_h,
                   av_h_thr = av_h_thr,
                   av_e_thr = av_e_thr,
                   sd_alph_h = sd_alph_h,
                   sd_h_thr = sd_h_thr,
                   sd_e_thr = sd_e_thr)

  dr1 <- read.delim("Run04_data.csv", sep = ",")
  dr1 <- rbind(dr1, dr)
  write.table(dr1, "Run04_data.csv", quote = FALSE,
              sep = ",", row.names = FALSE)
}
