#! /usr/bin/env node

// from https://stackoverflow.com/users/robertklep
/*
for(R=o=0,b=1.2,e='';R++<2160;R%80?o+=.033:(o=-2,b-=
.096,e+='\n')){r=t=K=0;do{r=(l=r)*l-(p=t)*p+o;t=2*l*
p+b}while(++K<15&l*l+p*p<4)e+='░▒▓ '[0|K/5]} throw e
*/

for (
  R = o = 0, b = 1.2, e = "";
  R++ < 2160;
  R % 80 ? (o += 0.033) : ((o = -2), (b -= 0.096), (e += "\n"))
) {
  r = t = K = 0;
  do {
    r = (l = r) * l - (p = t) * p + o;
    t = 2 * l * p + b;
  } while ((++K < 15) & (l * l + p * p < 4));
  e += "░▒▓ "[0 | (K / 5)];
}
throw e;
