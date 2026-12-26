#include "autodiff.h"

void ad_reset(AdTape *t)
{
    t->count = 0;
    t->failed = false;
}

static AdId record(AdTape *t, AdNode node)
{
    if (t->failed || t->count >= AD_CAPACITY) {
        t->failed = true;
        return AD_INVALID;
    }
    t->nodes[t->count] = node;
    return t->count++;
}

static bool valid(AdTape *t, AdId id)
{
    if (id >= t->count)
        t->failed = true;
    return !t->failed;
}

AdId ad_leaf(AdTape *t, double value)
{
    return record(t, (AdNode){value, 0, AD_INVALID, AD_INVALID, 0, 0});
}

AdId ad_add(AdTape *t, AdId a, AdId b)
{
    if (!valid(t, a) || !valid(t, b))
        return AD_INVALID;
    return record(t, (AdNode){t->nodes[a].value + t->nodes[b].value, 0, a, b, 1, 1});
}

AdId ad_mul(AdTape *t, AdId a, AdId b)
{
    if (!valid(t, a) || !valid(t, b))
        return AD_INVALID;
    double x = t->nodes[a].value, y = t->nodes[b].value;
    return record(t, (AdNode){x * y, 0, a, b, y, x});
}

AdId ad_relu(AdTape *t, AdId x)
{
    if (!valid(t, x))
        return AD_INVALID;
    double value = t->nodes[x].value;
    return record(t, (AdNode){value > 0 ? value : 0, 0, x, AD_INVALID, value > 0, 0});
}

bool ad_backward(AdTape *t, AdId output)
{
    if (!valid(t, output))
        return false;
    for (size_t i = 0; i < t->count; ++i)
        t->nodes[i].grad = 0;
    t->nodes[output].grad = 1;

    /* Operands always precede their users. Visit both edges even for x*x. */
    for (size_t i = output + 1; i > 0; --i) {
        const AdNode *node = &t->nodes[i - 1];
        if (node->left != AD_INVALID)
            t->nodes[node->left].grad += node->grad * node->dleft;
        if (node->right != AD_INVALID)
            t->nodes[node->right].grad += node->grad * node->dright;
    }
    return true;
}
