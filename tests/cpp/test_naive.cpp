#include "exrl/naive_book.hpp"
int main(){exrl::NaiveBook b(0,100);exrl::Fills f;b.add_limit(1,exrl::Side::Buy,50,5,f);b.add_limit(2,exrl::Side::Buy,50,3,f);b.add_limit(3,exrl::Side::Sell,49,6,f);return !(f.size()==2&&f[0].maker==1&&f[1].qty==1&&b.depth(exrl::Side::Buy,50)==2&&b.best_ask()==exrl::kNoAsk);}
