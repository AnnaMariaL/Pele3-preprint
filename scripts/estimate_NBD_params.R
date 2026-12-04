#!/bin/RScript
#Anna Maria Langmüller
#Aarhus University
#Pele3

#Packages----
rm(list = ls())
library(ggplot2)
library(dplyr)

#Data----
Pele <- read.csv("../data/empirical/Hill2016-FigS6.csv", header = FALSE)
colnames(Pele) <- c("CN", "hybrid_dysgenesis")
#Hill et al. 2016 (PLoS Genetics, Supplemental Figure 6)

set.seed(420)
#Variables----
p_has_te    <- 0.3
mu          <- 0.86 / (0.5 * p_has_te) #from emp. EE data 

#modify Hill et al. 2016 data 
Pele        <- Pele[-which(Pele$CN < 0.1), ] #remove non-carriers
Pele$CN     <- Pele$CN * 2 #modify to diploid genome 

#calculate NBD params
sigma_2     <- var(Pele$CN)
p           <- mu / sigma_2
r           <- mu^2 / (sigma_2 - mu)

sim_count <- 1e6

#Sim----
X       <- rnbinom(sim_count, size = r, prob = p)
nbd_sim <- data.frame(CN = X)

#EDA---
max_cn <- max(c(Pele$CN, quantile(X, 0.99)))  # clip extreme sim tail

sim_props <- nbd_sim %>%
  filter(CN <= max_cn) %>%
  count(CN) %>%
  mutate(prop = n / sim_count, source = "NBD simulation")

obs_props <- Pele %>%
  filter(CN <= max_cn) %>%
  count(CN) %>%
  mutate(prop = n / nrow(Pele), source = "Observed data")

combined <- bind_rows(sim_props, obs_props)


#Plot---
g <- ggplot(combined, aes(x = CN, y = prop, fill = source, colour = source))
g <- g + geom_col(
    data = filter(combined, source == "NBD simulation"),
    alpha = 0.4, width = 0.7)
g <- g + geom_point(
    data = filter(combined, source == "Observed data"),
    aes(y = prop), size = 3, shape = 21, stroke = 1.2)
g <- g + geom_segment( data = filter(combined, source == "Observed data"),
    aes(xend = CN, y = 0, yend = prop), linewidth = 0.8) 
g <- g + scale_fill_manual(values  = c("NBD simulation" = "steelblue",
                                "Observed data"  = "firebrick"))
g <- g + scale_colour_manual(values = c("NBD simulation" = "steelblue",
                                 "Observed data"   = "firebrick")) 
g <- g + scale_x_continuous(breaks = scales::pretty_breaks())
g <- g + scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  labs(
    x     = "Copy number (diploid)",
    y     = "Proportion",
    fill  = NULL,
    colour = NULL,
    title = "Observed P-element copy number vs. NBD"
  ) +
  theme_classic(base_size = 13) +
  theme(legend.position = "top")

g


#Likelihood----
obs <- c(Pele$CN)
n   <- length(obs)

obs_loglik <- sum(dnbinom(round(obs), size = r, prob = p, log = TRUE))

#simulations
MC_count <- 1e6

sim_logliks <- replicate(MC_count, {
  x_sim <- rnbinom(n, size = r, prob = p)
  sum(dnbinom(x_sim, size = r, prob = p, log = TRUE))
})

#calculate p-value
p_value <- mean(sim_logliks <= obs_loglik)
cat("Observed log-likelihood:", round(obs_loglik, 3), "\n")
cat("Monte Carlo p-value:     ", round(p_value, 3), "\n")

#visualize distribution

to_plot <- data.frame(loglik = sim_logliks)
g <- ggplot(to_plot, aes(x = loglik))
g <- g + geom_histogram(bins = 100, 
                        fill = "steelblue", alpha = 0.6, colour = "white")
g <- g +geom_vline(xintercept = obs_loglik, 
                   colour = "firebrick", linewidth = 1.2,linetype = "dashed")
g <- g +annotate("text", x = obs_loglik, y = Inf,
           label = paste0("Observed\np = ", round(p_value, 3)),
           colour = "firebrick", hjust = -0.1, vjust = 1.5, size = 4)
g <- g + labs(x = "Log-likelihood of sample under NBD",
              y = "Count (simulated samples)") 
g <- g + theme_classic(base_size = 13)
g
