#ifndef AUTOGENESIS_AUTODIFF_H
#define AUTOGENESIS_AUTODIFF_H

#include <stdbool.h>
#include <stddef.h>

/* Scalar reverse mode for auditing one sample. Each edge stores its local
   derivative at recording time. AD_INVALID denotes an absent edge. */
enum { AD_CAPACITY = 128, AD_INVALID = AD_CAPACITY };
typedef size_t AdId;
typedef struct {
    double value, grad;
    AdId left, right;
    double dleft, dright;
} AdNode;
typedef struct {
    AdNode nodes[AD_CAPACITY];
    size_t count;
    bool failed;
} AdTape;

/* Start with {0} or call ad_reset. IDs belong to one tape until reset.
   Invalid operands and overflow return AD_INVALID and fail the tape until reset. */
void ad_reset(AdTape *t);
AdId ad_leaf(AdTape *t, double value);
AdId ad_add(AdTape *t, AdId a, AdId b);
AdId ad_mul(AdTape *t, AdId a, AdId b);
AdId ad_relu(AdTape *t, AdId x);

/* Each successful call replaces nodes[i].grad with d(output)/d(node i). */
bool ad_backward(AdTape *t, AdId output);

#endif
